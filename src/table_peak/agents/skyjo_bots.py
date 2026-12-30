"""Hand-written Skyjo opponents for the fast simulator: the ladder a trained agent must climb.

``RANDOM``     uniform over legal actions.
``GREEDY``     takes low discards, swaps out its worst card, ignores columns and opponents.
``HEURISTIC``  one-turn lookahead over an evaluation of the board, averaged over the unseen
               cards. Its weights are tuned by ``training/skyjo_tune.py``.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from table_peak.games.skyjo.fast import (
    CARD,
    CURRENT,
    ENDER,
    FLIP,
    GONE,
    HIDDEN,
    MIN_CARD,
    NUM_ACTIONS,
    NUM_VALUES,
    PHASE,
    PILE,
    PILE_SIZE,
    PLACE,
    PLAYERS,
    ROUND_OVER,
    ROW,
    SCORE,
    SLOTS,
    STATUS,
    TOTAL,
    TURN,
    TURNS,
    UP,
    VAL,
    _next,
    _seed,
    game_over,
    is_legal,
    next_round,
    start_game,
    step,
    unseen_counts,
)

RANDOM = np.array([0.0])
GREEDY = np.array([1.0])

WEIGHT_NAMES = (
    "pair",  # share of a pair's column value counted as already cleared
    "pair_bonus",  # points added to that
    "hidden",  # cost of a face-down card beyond its expected value
    "deny",  # share of the next player's gain from our discard counted against us
    "close_margin",  # points by which we must lead to end the round
    "close_penalty",  # cost of ending it without that lead
    "draw_bias",  # preference for the deck over the discard
)
START_WEIGHTS = np.array([2.0, 0.3, 0.0, 0.0, 0.3, 2.0, 15.0, 0.0])
HEURISTIC = np.array(
    [2.0, 0.291, -1.667, -0.252, 0.427, 4.504, 11.018, 0.775]
)  # skyjo_tune, 20 generations
MAX_TURNS = 400  # per round, all players together; no sensible play gets near it


@njit(cache=True)
def _random_action(s, rng):
    n = 0
    for a in range(NUM_ACTIONS):
        n += is_legal(s, a)
    k = np.int64(_next(rng) % np.uint64(n))
    for a in range(NUM_ACTIONS):
        if is_legal(s, a):
            if k == 0:
                return a
            k -= 1
    return 0


@njit(cache=True)
def _greedy_action(s):
    b, u = VAL + s[CURRENT] * SLOTS, STATUS + s[CURRENT] * SLOTS
    worst, hidden = -1, -1
    for i in range(SLOTS):
        if s[u + i] == HIDDEN:
            hidden = i
        elif s[u + i] == UP and (worst < 0 or s[b + i] > s[b + worst]):
            worst = i
    turn = s[PHASE] == TURN
    card = s[PILE + s[PILE_SIZE] - 1] if turn else s[CARD]
    if card <= 4:
        if worst >= 0 and s[b + worst] > max(card, 5):
            return PLACE + worst
        if hidden >= 0:
            return PLACE + hidden
        if worst >= 0 and s[b + worst] > card:
            return PLACE + worst
    if turn:
        return 0
    if hidden >= 0:
        return FLIP + hidden
    return PLACE + worst


@njit(cache=True)
def _column_cost(v0, v1, v2, u0, u1, u2, mean, last, w):
    """Expected points this column will cost at the end of the round."""
    if u0 == GONE:
        return 0.0
    n_hidden = (u0 == HIDDEN) + (u1 == HIDDEN) + (u2 == HIDDEN)
    a = float(v0) if u0 == UP else mean
    b = float(v1) if u1 == UP else mean
    c = float(v2) if u2 == UP else mean
    total = a + b + c
    if n_hidden == 0 and v0 == v1 == v2:
        return 0.0
    if last:
        return total
    pair, third = -100.0, 0.0
    if u0 == UP and u1 == UP and v0 == v1:
        pair, third = a, c
    elif u0 == UP and u2 == UP and v0 == v2:
        pair, third = a, b
    elif u1 == UP and u2 == UP and v1 == v2:
        pair, third = b, a
    if pair > -100.0:
        total -= max(0.0, w[1] * (2 * pair + third) + w[2])
    return total + w[3] * n_hidden


@njit(cache=True)
def _board_cost(s, p, mean, last, w, columns):
    b, u = VAL + p * SLOTS, STATUS + p * SLOTS
    total = 0.0
    for c in range(4):
        columns[c] = _column_cost(
            s[b + c], s[b + c + 4], s[b + c + 8],
            s[u + c], s[u + c + 4], s[u + c + 8], mean, last, w,
        )  # fmt: skip
        total += columns[c]
    return total


@njit(cache=True)
def _with(s, p, slot, card, mean, last, w):
    """Cost of the slot's column once ``card`` lies face-up in it."""
    b, u = VAL + p * SLOTS, STATUS + p * SLOTS
    old_v, old_u = s[b + slot], s[u + slot]
    s[b + slot], s[u + slot] = card, UP
    c = slot % 4
    cost = _column_cost(
        s[b + c], s[b + c + 4], s[b + c + 8],
        s[u + c], s[u + c + 4], s[u + c + 8], mean, last, w,
    )  # fmt: skip
    s[b + slot], s[u + slot] = old_v, old_u
    return cost


@njit(cache=True)
def _best(s, card, prob, mean, last, w, columns, base, hidden, rival, deny, can_flip):
    """Cheapest way to use ``card``: (cost, action)."""
    p = s[CURRENT]
    b, u = VAL + p * SLOTS, STATUS + p * SLOTS
    mean_deny = 0.0
    for k in range(NUM_VALUES):
        mean_deny += prob[k] * deny[k]
    best, action = 1e9, 0
    for i in range(SLOTS):
        if s[u + i] == GONE:
            continue
        is_hidden = s[u + i] == HIDDEN
        # Face-down cards of a column are interchangeable.
        if is_hidden and (
            (i >= 4 and s[u + i - 4] == HIDDEN) or (i >= 8 and s[u + i - 8] == HIDDEN)
        ):
            continue
        rest = base - columns[i % 4]
        cost = rest + _with(s, p, i, card, mean, last, w)
        closes = not last and hidden - is_hidden == 0
        if closes and cost + w[5] >= rival:
            cost += w[6] + max(cost, 0.0)
        cost += mean_deny if is_hidden else deny[s[b + i] - MIN_CARD]
        if cost < best:
            best, action = cost, PLACE + i
        if is_hidden and can_flip:
            cost = deny[card - MIN_CARD]
            for k in range(NUM_VALUES):
                if prob[k] > 0:
                    one = rest + _with(s, p, i, k + MIN_CARD, mean, last, w)
                    if closes and one + w[5] >= rival:
                        one += w[6] + max(one, 0.0)
                    cost += prob[k] * one
            if cost < best:
                best, action = cost, FLIP + i
    return best, action


@njit(cache=True)
def _heuristic_action(s, w):
    p, players = s[CURRENT], s[PLAYERS]
    counts = np.zeros(NUM_VALUES, dtype=np.int64)
    unseen_counts(s, counts)
    n = np.maximum(counts.sum(), 1)
    prob = counts / float(n)
    mean = 0.0
    for k in range(NUM_VALUES):
        mean += prob[k] * (k + MIN_CARD)
    last = s[ENDER] >= 0
    columns, scratch = np.zeros(4), np.zeros(4)

    rival = 1e9
    for q in range(players):
        if q != p:
            rival = min(rival, _board_cost(s, q, mean, True, w, scratch))

    # What the next player would gain from each card we might leave on the pile.
    deny = np.zeros(NUM_VALUES)
    q = (p + 1) % players
    if s[ENDER] != q and w[4] != 0.0:
        before = _board_cost(s, q, mean, last, w, scratch)
        for k in range(NUM_VALUES):
            gain = 0.0
            for i in range(SLOTS):
                if s[STATUS + q * SLOTS + i] != GONE:
                    after = before - scratch[i % 4] + _with(s, q, i, k + MIN_CARD, mean, last, w)
                    gain = max(gain, before - after)
            deny[k] = w[4] * gain

    base = _board_cost(s, p, mean, last, w, columns)
    hidden = 0
    for i in range(SLOTS):
        hidden += s[STATUS + p * SLOTS + i] == HIDDEN
    args = (prob, mean, last, w, columns, base, hidden, rival, deny)
    if s[PHASE] != TURN:
        return _best(s, s[CARD], *args, True)[1]
    take, action = _best(s, s[PILE + s[PILE_SIZE] - 1], *args, False)
    draw = -w[7]
    for k in range(NUM_VALUES):
        if prob[k] > 0:
            draw += prob[k] * _best(s, k + MIN_CARD, *args, True)[0]
    return action if take < draw else 0


@njit(cache=True)
def bot_action(s, bot, rng):
    if s[TURNS] > MAX_TURNS:  # two passive bots could shuffle cards for ever
        u = STATUS + s[CURRENT] * SLOTS
        for i in range(SLOTS):
            if s[u + i] == HIDDEN:
                return PLACE + i
    if bot[0] == 0.0:
        return _random_action(s, rng)
    if bot[0] == 1.0:
        return _greedy_action(s)
    return _heuristic_action(s, bot)


@njit(cache=True)
def _play(s, rng, bots, whole_game):
    """Play to the end of the round or of the game."""
    while True:
        while s[PHASE] != ROUND_OVER:
            step(s, bot_action(s, bots[s[CURRENT]], rng), rng)
        if not whole_game or game_over(s):
            return
        next_round(s, rng)


@njit(cache=True, parallel=True)
def _duel(seeds, a, b, setup_a, setup_b, whole_game):
    games = 2 * len(seeds)
    points = np.zeros(games)
    margins = np.zeros(games)
    width = max(len(a), len(b))
    for i in prange(games):
        seat = i % 2  # the seat of a; both seatings get the same shuffles
        bots = np.zeros((2, width))
        bots[seat, : len(a)] = a
        bots[1 - seat, : len(b)] = b
        s = np.zeros(ROW, dtype=np.int16)
        rng = np.array([_seed(seeds[i // 2])])
        start_game(s, 2, (setup_a << seat) | (setup_b << (1 - seat)), rng)
        _play(s, rng, bots, whole_game)
        me, other = s[TOTAL + seat], s[TOTAL + 1 - seat]
        points[i] = 1.0 if me < other else (0.5 if me == other else 0.0)
        margins[i] = s[SCORE + 1 - seat] - s[SCORE + seat]
    return points, margins


def duel(a, b, pairs, *, seed=0, whole_game=True, setup_a=0, setup_b=0):
    """Play ``pairs`` deals twice, swapping seats. Returns (points of a, margins), per pair."""
    seeds = np.arange(seed, seed + pairs, dtype=np.int64)
    points, margins = _duel(seeds, a, b, setup_a, setup_b, whole_game)
    return points.reshape(-1, 2).mean(1), margins.reshape(-1, 2).mean(1)


def rate(per_pair) -> str:
    """Mean with a 95% interval; the pair, not the game, is the independent unit."""
    half = 1.96 * per_pair.std() / np.sqrt(len(per_pair))
    return f"{per_pair.mean():.3f} ± {half:.3f}"
