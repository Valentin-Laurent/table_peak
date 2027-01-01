"""Batched two-player Skyjo for training: observations, rewards, and matches against bots.

Skyjo is close to a perfect-information game with dice: nobody sees face-down cards, their
owner included, and the only secret is a drawn card, which becomes public in the same turn.
So the observation is the whole public state and plain self-play is sound; no opponent-range
tracking is needed.

Rewards are changes in the chance of winning the game. ``win_table`` gives that chance between
rounds, from the two totals and who starts, so each round is a short episode of its own.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from table_peak.agents.skyjo_bots import bot_action
from table_peak.games.skyjo.fast import (
    CARD,
    CURRENT,
    DECK,
    DECK_LEFT,
    ENDER,
    FLIP,
    GONE,
    HIDDEN,
    MIN_CARD,
    NUM_VALUES,
    PHASE,
    PILE,
    PILE_SIZE,
    PLACE,
    PLAYERS,
    ROUND_OVER,
    SCORE,
    SETUP,
    SLOTS,
    STATUS,
    TARGET,
    TOTAL,
    TURN,
    TURNS,
    UP,
    VAL,
    _next,
    game_over,
    next_round,
    start_game,
    step,
    unseen_counts,
)

LOW = -30  # totals below this are treated as this
SIZE = TARGET - LOW
FORCE_AFTER = 200  # turns in a round after which every move must turn a card face-up

SLOT_KINDS = NUM_VALUES + 2
OBS_SIZE = 2 * SLOTS * SLOT_KINDS + 2 * NUM_VALUES + NUM_VALUES + 2 + 12


@njit(cache=True)
def _canonical(s, p, order, keys):
    """Sort the grid so that equivalent grids look the same. order[i] = real slot of place i."""
    b, u = VAL + p * SLOTS, STATUS + p * SLOTS
    cols = np.zeros(4, dtype=np.int64)
    rows = np.zeros((4, 3), dtype=np.int64)
    kind = np.zeros((4, 3), dtype=np.int64)
    for c in range(4):
        for r in range(3):
            i = c + 4 * r
            k = 0 if s[u + i] == GONE else (1 if s[u + i] == HIDDEN else 2 + s[b + i] - MIN_CARD)
            j = r
            while j > 0 and kind[c, j - 1] < k:
                kind[c, j], rows[c, j] = kind[c, j - 1], rows[c, j - 1]
                j -= 1
            kind[c, j], rows[c, j] = k, i
    for c in range(4):
        cols[c] = -((kind[c, 0] * 20 + kind[c, 1]) * 20 + kind[c, 2])
    place = np.argsort(cols, kind="mergesort")
    for n in range(4):
        for r in range(3):
            order[3 * n + r] = rows[place[n], r]
            keys[3 * n + r] = kind[place[n], r]


@njit(cache=True)
def _encode(s, obs, mask, order):
    obs[:] = 0
    mask[:] = False
    p = s[CURRENT]
    q = 1 - p
    keys = np.zeros(SLOTS, dtype=np.int64)
    counts = np.zeros(NUM_VALUES, dtype=np.int64)
    unseen_counts(s, counts)
    unseen = counts.sum()
    mean = 0.0
    for k in range(NUM_VALUES):
        mean += counts[k] * (k + MIN_CARD) / unseen
    at = 0
    extra = 2 * SLOTS * SLOT_KINDS + 3 * NUM_VALUES + 2
    # The opponent first, so that ``order`` and ``keys`` end up describing our own grid.
    for who in (1, 0):
        player = q if who else p
        _canonical(s, player, order, keys)
        at = who * SLOTS * SLOT_KINDS
        hidden, seen = 0, 0
        for i in range(SLOTS):
            obs[at + i * SLOT_KINDS + keys[i]] = 1
            hidden += keys[i] == 1
            seen += keys[i] - 2 + MIN_CARD if keys[i] >= 2 else 0
        obs[extra + 3 * who] = hidden / 12
        obs[extra + 3 * who + 1] = (seen + hidden * mean) / 40
        obs[extra + 3 * who + 2] = s[TOTAL + player] / TARGET
    at = 2 * SLOTS * SLOT_KINDS
    turn = s[PHASE] == TURN
    obs[at + s[PILE + s[PILE_SIZE] - 1] - MIN_CARD] = 1
    if not turn:
        obs[at + NUM_VALUES + s[CARD] - MIN_CARD] = 1
    at += 2 * NUM_VALUES
    for k in range(NUM_VALUES):
        obs[at + k] = counts[k] / 10
    at += NUM_VALUES
    obs[at] = turn
    obs[at + 1] = not turn
    obs[extra + 6] = s[ENDER] >= 0
    obs[extra + 7] = s[DECK_LEFT] / 125
    obs[extra + 8] = mean / 6
    obs[extra + 9] = obs[extra + 1] - obs[extra + 4]
    obs[extra + 10] = obs[extra + 2] - obs[extra + 5]
    obs[extra + 11] = s[TURNS] / 50

    forced = s[TURNS] > FORCE_AFTER
    mask[0] = turn and not forced
    for i in range(SLOTS):
        # Equal cards of a column sit side by side and are interchangeable: offer the first.
        repeat = i % 3 > 0 and keys[i] == keys[i - 1]
        if keys[i] == 0 or repeat:
            continue
        mask[PLACE + i] = not forced or keys[i] == 1
        mask[FLIP + i] = not turn and keys[i] == 1
    if not mask.any():  # forced, but this player has nothing left to turn (final turns)
        mask[PLACE] = True


@njit(cache=True)
def _real_action(action, order):
    if action == 0:
        return 0
    base = FLIP if action >= FLIP else PLACE
    return base + order[action - base]


@njit(cache=True, parallel=True)
def encode_batch(states, obs, masks, orders):
    for i in prange(len(states)):
        _encode(states[i], obs[i], masks[i], orders[i])


@njit(cache=True)
def win_chance(table, mine, other, starts):
    """Chance of winning from these totals, before the next round (or after the last one)."""
    if mine >= TARGET or other >= TARGET:
        return 1.0 if mine < other else (0.5 if mine == other else 0.0)
    return table[max(mine, LOW) - LOW, max(other, LOW) - LOW, starts]


@njit(cache=True, parallel=True)
def step_batch(states, rngs, actions, orders, table, rewards, dones, results):
    """Act in every game. At a round's end: reward for the actor, then deal the next round.

    results[i] = (score of the round's starter, of the other, whether the starter ended it),
    meaningful where dones[i].
    """
    for i in prange(len(states)):
        s, rng = states[i], rngs[i]
        p = s[CURRENT]
        step(s, _real_action(actions[i], orders[i]), rng)
        dones[i] = s[PHASE] == ROUND_OVER
        rewards[i] = 0.0
        if not dones[i]:
            continue
        q = 1 - p
        ender = s[ENDER]
        # Both players moved in turn, so the starter follows from the parity of the turns.
        first = p if s[TURNS] % 2 == 1 else q
        results[i, 0], results[i, 1] = s[SCORE + first], s[SCORE + 1 - first]
        results[i, 2] = ender == first
        before = win_chance(
            table, s[TOTAL + p] - s[SCORE + p], s[TOTAL + q] - s[SCORE + q], int(first == p)
        )
        after = win_chance(table, s[TOTAL + p], s[TOTAL + q], int(ender == p))
        rewards[i] = after - before
        if game_over(s):
            start_game(s, 2, s[SETUP], rng)
        else:
            next_round(s, rng)


@njit(cache=True)
def _plant(s, rng):
    """Give a random player part of a column of a random value, face up.

    Either a pair, a pair with the third card on the pile, one card with its match on the pile,
    or a pair whose third card lies face up in the next player's grid.
    """
    value = np.int64(_next(rng) % np.uint64(NUM_VALUES)) + MIN_CARD
    player = np.int64(_next(rng) % np.uint64(s[PLAYERS]))
    other = (player + 1) % s[PLAYERS]
    column = np.int64(_next(rng) % np.uint64(4))
    spare = np.int64(_next(rng) % np.uint64(3))  # the row that stays as it was dealt
    top = PILE + s[PILE_SIZE] - 1
    wanted = [VAL + player * SLOTS + column + 4 * r for r in range(3) if r != spare]
    third = VAL + player * SLOTS + column + 4 * spare
    if s[third] == value:
        return
    kind = _next(rng) % np.uint64(4)
    if kind == 1:
        wanted.append(top)
    elif kind == 2:
        wanted[1] = top
    elif kind == 3:
        wanted.append(VAL + other * SLOTS + np.int64(_next(rng) % np.uint64(SLOTS)))
    shown = 1 if kind == 2 else 3 if kind == 3 else 2
    taken = 0
    for place in wanted:
        if s[place] != value:
            # Swap with a card nobody has seen: from the deck, so the cards stay a real deck.
            at = -1
            for k in range(s[DECK_LEFT]):
                if s[DECK + k] == value:
                    at = DECK + k
                    break
            if at < 0:
                break
            s[at], s[place] = s[place], s[at]
        taken += 1
    if taken >= 2:
        for place in wanted[: min(shown, taken)]:
            s[place - VAL + STATUS] = UP


@njit(cache=True)
def plant_pairs(states, rngs, fresh, planted, share):
    """Turn a share of the freshly dealt rounds into positions with a pair on offer.

    Self-play alone stops visiting pairs of high cards long before it learns to start and to
    clear them, and then refuses to: it stays blind to what it never sees. ``planted`` marks
    these rounds.
    """
    for i in range(len(states)):
        if fresh[i]:
            planted[i] = _next(rngs[i]) % np.uint64(1000) < np.uint64(round(1000 * share))
            if planted[i]:
                _plant(states[i], rngs[i])


@njit(cache=True, parallel=True)
def _sweep(table, new, mine, other, ends, weight):
    for a in prange(SIZE):
        for b in range(SIZE):
            total = 0.0
            for k in range(len(weight)):
                ma, mb = a + LOW + mine[k], b + LOW + other[k]
                total += weight[k] * win_chance(table, ma, mb, ends[k])
            new[a, b, 1] = total
    for a in range(SIZE):
        for b in range(SIZE):
            new[a, b, 0] = 1 - new[b, a, 1]


def win_table(results, sweeps=25):
    """Chance of winning from any two totals, if rounds keep going as in ``results``."""
    rows, counts = np.unique(np.asarray(results, dtype=np.int64), axis=0, return_counts=True)
    weight = counts / counts.sum()
    gap = np.arange(SIZE)[None, :] - np.arange(SIZE)[:, None]
    table = np.repeat((1 / (1 + np.exp(-gap / 15.0)))[:, :, None], 2, axis=2)
    new = table.copy()
    for _ in range(sweeps):
        _sweep(table, new, rows[:, 0], rows[:, 1], rows[:, 2], weight)
        table, new = new, table
    return table


@njit(cache=True, parallel=True)
def bot_rounds(states, rngs, bot, results):
    """One round of a bot against itself per game, to start the win table from."""
    for i in prange(len(states)):
        s = states[i]
        first = s[CURRENT]
        while s[PHASE] != ROUND_OVER:
            step(s, bot_action(s, bot, rngs[i]), rngs[i])
        results[i, 0], results[i, 1] = s[SCORE + first], s[SCORE + 1 - first]
        results[i, 2] = s[ENDER] == first


@njit(cache=True, parallel=True)
def advance(states, rngs, bot, seats, live):
    """Let the bot play every game on to the other seat's next decision, or to the end."""
    for i in prange(len(states)):
        s = states[i]
        while live[i]:
            if s[PHASE] == ROUND_OVER:
                if game_over(s):
                    live[i] = False
                else:
                    next_round(s, rngs[i])
            elif s[CURRENT] != seats[i]:
                step(s, bot_action(s, bot, rngs[i]), rngs[i])
            else:
                break


@njit(cache=True, parallel=True)
def act(states, rngs, rows, actions, orders):
    for k in prange(len(rows)):
        i = rows[k]
        step(states[i], _real_action(actions[k], orders[k]), rngs[i])


@njit(cache=True)
def deal_next(states, rngs, live):
    """Deal the next round in every live game whose round is over; retire finished games."""
    for i in range(len(states)):
        if live[i] and states[i, PHASE] == ROUND_OVER:
            if game_over(states[i]):
                live[i] = False
            else:
                next_round(states[i], rngs[i])
