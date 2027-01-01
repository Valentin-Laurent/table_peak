"""What the Skyjo agent does, and what each of its habits is worth.

    python -m table_peak.analysis.skyjo_habits --out runs/skyjo/habits --pairs 4000

``record`` plays the agent against itself and describes every decision in a player's terms:
which card, where it went, whether it cleared or paired a column, what it left on the pile.
``match`` plays the agent against a copy of itself that may not use one habit (a ban). Any ban
costs something merely by overruling the agent, so each is compared with a control: a copy
denied its favourite move equally often, at random moments.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from numba import njit, prange

from table_peak.agents.skyjo_bots import rate
from table_peak.agents.skyjo_neural import load_net
from table_peak.games.skyjo.fast import (
    CARD,
    CURRENT,
    ENDER,
    FLIP,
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
    SLOTS,
    STATUS,
    TOTAL,
    TURN,
    TURNS,
    UP,
    VAL,
    new_games,
    unseen_counts,
)
from table_peak.training import skyjo_env as env
from table_peak.training import skyjo_many as many

NONE = -99  # "no such card"

# What ``_look`` reports about a move.
LOOK = (
    "phase",  # 0 start of a turn, 1 holding a drawn card
    "turn",  # the player's n-th turn of the round, from 1
    "card",  # the card in play: top of the pile, or the drawn one
    "move",  # 0 draw, 1 place the card, 2 discard it and flip
    "covers",  # value of the face-up card replaced; NONE if face-down or not placing
    "clears",  # the card completes a column
    "pairs",  # it makes a pair of equal cards in a column that can still be cleared
    "breaks",  # it replaces one card of such a pair
    "leaves",  # the card left on the pile; NONE if unknown
    "gives",  # that card would complete a column for the next player
    "closes",  # the player's last face-down card is turned up, ending the round
    "hidden",  # own face-down cards before the move
    "their_hidden",  # the fewest any opponent has
    "lead",  # expected points ahead of the best opponent, before the move, times 10
    "last",  # an opponent has ended the round: this is the final turn
    "fresh",  # the slot is in a column with no face-up card
    "open_pair",  # the player has a pair whose third card is missing
    "needed",  # the card in play completes one of the player's columns
    "total_lead",  # points ahead of the best opponent in the game, before this round
)
FIELD = {name: i for i, name in enumerate(LOOK)}


@njit(cache=True)
def _column(s, player, slot):
    """The two other slots of this slot's column."""
    c, r = slot % 4, slot // 4
    base = player * SLOTS
    return base + c + 4 * ((r + 1) % 3), base + c + 4 * ((r + 2) % 3)


@njit(cache=True)
def _wants(s, player, card):
    """Whether ``card`` completes a column of this player's."""
    for i in range(SLOTS):
        a, b = _column(s, player, i)
        here = player * SLOTS + i
        ready = s[STATUS + a] == UP and s[STATUS + b] == UP and s[VAL + a] == card == s[VAL + b]
        other = s[STATUS + here] == HIDDEN or (s[STATUS + here] == UP and s[VAL + here] != card)
        if ready and other:
            return True
    return False


@njit(cache=True)
def _has_pair(s, player):
    for c in range(4):
        for r in range(3):
            a, b = _column(s, player, c + 4 * r)
            if s[STATUS + a] == UP and s[STATUS + b] == UP and s[VAL + a] == s[VAL + b]:
                return True
    return False


@njit(cache=True)
def _context(s, out):
    """The fields that do not depend on the move."""
    p, players = s[CURRENT], s[PLAYERS]
    counts = np.zeros(NUM_VALUES, dtype=np.int64)
    unseen_counts(s, counts)
    mean = 0.0
    for k in range(NUM_VALUES):
        mean += counts[k] * (k + MIN_CARD) / max(counts.sum(), 1)
    cost, hidden = np.zeros(players), np.zeros(players)
    for who in range(players):
        for i in range(SLOTS):
            at = who * SLOTS + i
            if s[STATUS + at] == HIDDEN:
                hidden[who] += 1
                cost[who] += mean
            elif s[STATUS + at] == UP:
                cost[who] += s[VAL + at]
    rival, fewest, total = 1e9, SLOTS, 10_000
    for q in range(players):
        if q != p:
            rival, fewest = min(rival, cost[q]), min(fewest, hidden[q])
            total = min(total, s[TOTAL + q])
    out[:] = 0
    out[0] = s[PHASE] != TURN
    out[1] = s[TURNS] // players + 1
    out[2] = s[PILE + s[PILE_SIZE] - 1] if s[PHASE] == TURN else s[CARD]
    out[11], out[12] = hidden[p], fewest
    out[13] = round(10 * (rival - cost[p]))
    out[14] = s[ENDER] >= 0
    out[16] = _has_pair(s, p)
    out[17] = _wants(s, p, out[2])
    out[18] = total - s[TOTAL + p]


@njit(cache=True)
def _look(s, action, out):
    """Describe a simulator action. ``out`` already holds the context."""
    p = s[CURRENT]
    out[3:11] = 0
    out[4] = out[8] = NONE
    out[15] = 0
    if action == 0:
        return
    flip = action >= FLIP
    slot = action - (FLIP if flip else PLACE)
    here = p * SLOTS + slot
    a, b = _column(s, p, slot)
    up_a, up_b = s[STATUS + a] == UP, s[STATUS + b] == UP
    face_up = s[STATUS + here] == UP
    out[3] = 2 if flip else 1
    out[15] = not (up_a or up_b or face_up)
    if flip:
        out[8] = out[2]
    else:
        card = out[2]
        same_a, same_b = up_a and s[VAL + a] == card, up_b and s[VAL + b] == card
        out[5] = same_a and same_b
        out[6] = same_a != same_b
        if face_up:
            old = s[VAL + here]
            out[4] = out[8] = old
            out[7] = old != card and ((up_a and s[VAL + a] == old) or (up_b and s[VAL + b] == old))
    if out[8] != NONE:
        out[9] = _wants(s, (p + 1) % s[PLAYERS], out[8])
    out[10] = not face_up and out[11] == 1 and not out[14]


# A ban returns True for a move the copy may not play. Codes, with a threshold t:
@njit(cache=True)
def _banned(ban, t, x):
    card, move, covers = x[2], x[3], x[4]
    take = x[0] == 0 and move == 1
    keep = x[0] == 1 and move == 1
    if ban == 1:  # takes no discard above t
        return take and card > t
    if ban == 2:  # ... unless it clears or pairs a column
        return take and card > t and not x[5] and not x[6]
    if ban == 3:  # takes every discard of t or less
        return move == 0 and card <= t
    if ban == 4:  # never clears a column of cards above 0
        return x[5] == 1 and card > 0
    if ban == 5:  # never pairs cards above t
        return x[6] == 1 and card > t
    if ban == 6:  # keeps no drawn card above t, unless it clears or pairs a column
        return keep and card > t and not x[5] and not x[6]
    if ban == 7:  # keeps every drawn card of t or less
        return move == 2 and card <= t
    if ban == 8:  # does not end the round unless ahead by t
        return x[10] == 1 and x[13] < 10 * t
    if ban == 9:  # ends the round whenever it can (bans everything else, see _restrict)
        return x[11] == 1 and not x[14] and x[10] == 0 and move != 0
    if ban == 10:  # never leaves a card that completes the opponent's column
        return x[9] == 1
    if ban == 11:  # puts cards on face-down slots only, while it has some
        return move == 1 and covers != NONE and x[11] > 0 and not x[5]
    if ban == 12:  # puts cards on face-up cards above t first, while it has some
        return move == 1 and covers == NONE
    if ban == 13:  # never breaks a pair
        return x[7] == 1
    if ban == 14:  # touches no untouched column
        return x[15] == 1
    return False


@njit(cache=True)
def _restrict(s, mask, order, ban, t):
    """Remove the banned moves, unless nothing would be left."""
    x = np.zeros(len(LOOK), dtype=np.int64)
    _context(s, x)
    keep = np.zeros(NUM_ACTIONS, dtype=np.bool_)
    for m in range(NUM_ACTIONS):
        if mask[m]:
            _look(s, _real(m, order), x)
            keep[m] = not _banned(ban, t, x)
    if keep.any():
        mask[:] = keep


@njit(cache=True)
def _real(m, order):
    if m == 0:
        return 0
    base = FLIP if m >= FLIP else PLACE
    return base + order[m - base]


@njit(cache=True, parallel=True)
def _restrict_all(states, masks, orders, ban, t):
    for i in prange(len(states)):
        _restrict(states[i], masks[i], orders[i], ban, t)


@njit(cache=True, parallel=True)
def _look_all(states, moves, orders, out):
    for i in prange(len(states)):
        _context(states[i], out[i])
        _look(states[i], _real(moves[i], orders[i]), out[i])


def _choose(net, states):
    """Batched: legal moves, the network's preference for each, and the slot order."""
    if isinstance(net, many.ManyNet):
        return many.choose(net, states)
    n = len(states)
    obs = np.empty((n, env.OBS_SIZE), dtype=np.float32)
    masks = np.empty((n, NUM_ACTIONS), dtype=np.bool_)
    orders = np.empty((n, SLOTS), dtype=np.int64)
    env.encode_batch(states, obs, masks, orders)
    return masks, net(torch.from_numpy(obs), torch.from_numpy(masks))[0].numpy(), orders


@torch.no_grad()
def record(net, games, seed=3_000_000_000, players=2):
    """Self-play. One line per decision: the fields of ``LOOK``."""
    states, rngs = new_games(seed + np.arange(games), players)
    live = np.ones(games, dtype=np.bool_)
    out: list[np.ndarray] = []
    while True:
        env.deal_next(states, rngs, live)
        rows = np.flatnonzero(live & (states[:, PHASE] != ROUND_OVER))
        if len(rows) == 0:
            return np.concatenate(out)
        part = states[rows]
        _, logits, orders = _choose(net, part)
        moves = logits.argmax(-1)
        x = np.empty((len(rows), len(LOOK)), dtype=np.int64)
        _look_all(part, moves, orders, x)
        out.append(x)
        env.act(states, rngs, rows, moves, orders)


@torch.no_grad()
def match(net, ban, t=0, pairs=4000, seed=4_000_000_000, overrule=0.0, players=2):
    """The restricted copy's points per deal, and how often it was overruled.

    It sits in each seat in turn, with unrestricted copies in the others. With more than two
    players, the points are times the number of players over two: 0.5 stays the fair share.

    ``overrule`` > 0 is the control: no ban, but the favourite move is denied that often.
    """
    n = players * pairs
    states, rngs = new_games(seed + np.arange(n) // players, players)
    seats = np.arange(n) % players
    live = np.ones(n, dtype=np.bool_)
    pick = np.random.default_rng(seed)
    changed = decisions = 0
    while True:
        env.deal_next(states, rngs, live)
        rows = np.flatnonzero(live & (states[:, PHASE] != ROUND_OVER))
        if len(rows) == 0:
            break
        part = states[rows]
        masks, logits, orders = _choose(net, part)
        moves = logits.argmax(-1)
        mine = np.flatnonzero(part[:, CURRENT] == seats[rows])
        allowed = masks[mine]
        if overrule:
            several = allowed.sum(1) > 1
            deny = np.flatnonzero((pick.random(len(mine)) < overrule) & several)
            allowed[deny, moves[mine][deny]] = False
        else:
            _restrict_all(part[mine], allowed, orders[mine], ban, t)
        forced = np.where(allowed, logits[mine], -np.inf).argmax(-1)
        changed += int((forced != moves[mine]).sum())
        decisions += len(mine)
        moves[mine] = forced
        env.act(states, rngs, rows, moves, orders)
    totals = states[:, TOTAL : TOTAL + players]
    best = totals == totals.min(1, keepdims=True)
    points = (best / best.sum(1, keepdims=True))[np.arange(n), seats]
    return points.reshape(-1, players).mean(1) * players / 2, changed / decisions


@torch.no_grad()
def completes(net, rounds=60_000, seed=77):
    """Share of chances to complete a column that the agent takes, by card.

    Measured on planted pairs, since real games rarely offer the high cards.
    """
    states, rngs = new_games(seed + np.arange(rounds))
    every = np.ones(rounds, dtype=np.bool_)
    env.plant_pairs(states, rngs, every, np.zeros(rounds, dtype=np.bool_), 1.0)
    _, logits, orders = _choose(net, states)
    x = np.empty((rounds, len(LOOK)), dtype=np.int64)
    _look_all(states, logits.argmax(-1), orders, x)
    x = x[x[:, FIELD["needed"]] == 1]
    cards, done = x[:, FIELD["card"]], x[:, FIELD["clears"]]
    return {card: float(done[cards == card].mean()) for card in range(-2, 13)}


@torch.no_grad()
def starts_pairs(net, rounds=60_000, seed=77):
    """Share of first turns that take the discard when it matches one face-up card, by card."""
    states, _ = new_games(seed + np.arange(rounds))
    at = np.arange(rounds)
    mine = states[:, VAL : VAL + 2 * SLOTS].reshape(rounds, 2, SLOTS)[at, states[:, CURRENT]]
    card = states[at, PILE + states[:, PILE_SIZE] - 1]
    fits = (mine[:, :2] == card[:, None]).sum(1) == 1  # the first two cards are face up
    _, logits, orders = _choose(net, states[fits])
    x = np.empty((int(fits.sum()), len(LOOK)), dtype=np.int64)
    _look_all(states[fits], logits.argmax(-1), orders, x)
    cards, pairs = x[:, FIELD["card"]], x[:, FIELD["pairs"]]
    return {c: float(pairs[cards == c].mean()) for c in range(1, 13)}


HABITS: list[tuple[str, int, int]] = [
    *[(f"takes no discard above {t}", 1, t) for t in (-1, 0, 2, 4)],
    *[(f"takes no discard above {t}, unless it pairs or clears", 2, t) for t in (0, 2, 4)],
    *[(f"takes every discard of {t} or less", 3, t) for t in (2, 4, 5)],
    ("never clears a column of cards above 0", 4, 0),
    *[(f"never pairs cards above {t}", 5, t) for t in (0, 4, 8)],
    *[(f"keeps no drawn card above {t}, unless it pairs or clears", 6, t) for t in (2, 4, 6)],
    *[(f"keeps every drawn card of {t} or less", 7, t) for t in (4, 5, 6)],
    *[(f"ends the round only when ahead by {t}", 8, t) for t in (0, 5, 10)],
    ("ends the round as soon as it can", 9, 0),
    ("never leaves a card that completes the opponent's column", 10, 0),
    ("covers face-down cards first", 11, 0),
    ("covers face-up cards first", 12, 0),
    ("never breaks a pair", 13, 0),
    ("starts no new column while it has another choice", 14, 0),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--pairs", type=int, default=4000)
    parser.add_argument("--games", type=int, default=4000)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    net = load_net()
    np.savez_compressed(out / "moves.npz", x=record(net, args.games), fields=np.array(LOOK))
    with (out / "habits.jsonl").open("a") as log:
        for name, ban, t in HABITS:
            began = time.time()
            points, share = match(net, ban, t, args.pairs)
            control, _ = match(net, 0, 0, args.pairs // 2, overrule=max(share, 1e-6))
            line = {
                "habit": name,
                "score": rate(points),
                "overruled": round(share, 4),
                "control": rate(control),
                "seconds": round(time.time() - began),
            }
            log.write(json.dumps(line) + "\n")
            log.flush()
            print(line, flush=True)


if __name__ == "__main__":
    main()
