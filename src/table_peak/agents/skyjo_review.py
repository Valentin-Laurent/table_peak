"""Scores the decisions of a two-player Skyjo round by simulating how each option turns out.

This is backgammon's error rate, for Skyjo: the cost of a decision is the chance of winning the
game it gave away, compared with the best option. Luck does not enter, so far fewer games are
needed to compare two players than by counting wins.

For each option the unseen cards are reshuffled many times and the trained agent plays both
sides to the end of the round. All options of a decision face the same shuffles. A first, small
batch picks the options worth a closer look, and a larger one compares those.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numba import njit, prange

from table_peak.agents.skyjo_neural import load_net, load_table, observe, to_action, to_row
from table_peak.games.skyjo import actions as sk
from table_peak.games.skyjo.fast import (
    CURRENT,
    DECK,
    DECK_LEFT,
    DECK_SIZE,
    ENDER,
    FLIP,
    HIDDEN,
    NUM_ACTIONS,
    PHASE,
    PLACE,
    ROUND_OVER,
    SLOTS,
    STATUS,
    TOTAL,
    VAL,
    _shuffle,
    step,
)
from table_peak.training.skyjo_env import OBS_SIZE, SLOT_KINDS, act, encode_batch, win_chance


@dataclass(frozen=True, slots=True)
class Decision:
    turn: int  # the seat's n-th turn of the round, from 1
    seat: int
    situation: str
    played: str
    best: str
    cost: float  # win chance given away: 0 for the best option, else an estimate
    margin: float  # 95% margin of the cost


@njit(cache=True, parallel=True)
def _reshuffle(states, rngs):
    """Deal the cards nobody can see again: the deck and both grids' face-down cards."""
    for i in prange(len(states)):
        s = states[i]
        cards = np.empty(DECK_SIZE, dtype=np.int16)
        n = 0
        for k in range(s[DECK_LEFT]):
            cards[n] = s[DECK + k]
            n += 1
        for k in range(2 * SLOTS):
            if s[STATUS + k] == HIDDEN:
                cards[n] = s[VAL + k]
                n += 1
        _shuffle(cards, n, rngs[i])
        n = 0
        for k in range(s[DECK_LEFT]):
            s[DECK + k] = cards[n]
            n += 1
        for k in range(2 * SLOTS):
            if s[STATUS + k] == HIDDEN:
                s[VAL + k] = cards[n]
                n += 1


@njit(cache=True, parallel=True)
def _step_all(states, moves, rngs):
    for i in prange(len(states)):
        step(states[i], moves[i], rngs[i])


@njit(cache=True)
def _results(states, seat, table, out):
    for i in range(len(states)):
        s = states[i]
        out[i] = win_chance(table, s[TOTAL + seat], s[TOTAL + 1 - seat], int(s[ENDER] == seat))


@torch.no_grad()
def simulate(
    row: np.ndarray, moves: list[int], count: int, seed: int, net: Any, table: np.ndarray
) -> np.ndarray:
    """Win chance of the player to move, after each simulator move: one line per move."""
    seat = int(row[CURRENT])
    states = np.tile(row, (len(moves) * count, 1))
    streams = np.random.default_rng(seed).integers(1, 2**63, size=(count, 1), dtype=np.uint64)
    rngs = np.tile(streams, (len(moves), 1))
    _reshuffle(states, rngs)
    _step_all(states, np.repeat(np.array(moves, dtype=np.int64), count), rngs)
    while len(rows := np.flatnonzero(states[:, PHASE] != ROUND_OVER)):
        obs = np.empty((len(rows), OBS_SIZE), dtype=np.float32)
        masks = np.empty((len(rows), NUM_ACTIONS), dtype=np.bool_)
        orders = np.empty((len(rows), SLOTS), dtype=np.int64)
        encode_batch(states[rows], obs, masks, orders)
        choice = net(torch.from_numpy(obs), torch.from_numpy(masks))[0].argmax(-1).numpy()
        act(states, rngs, rows, choice, orders)
    out = np.empty(len(states))
    _results(states, seat, table, out)
    return out.reshape(len(moves), count)


def _options(inner: Any, row: np.ndarray, played: int) -> tuple[list[int], int]:
    """Simulator moves worth telling apart, and the index of the one that was played.

    Equal cards of a column are interchangeable, so only the first of them is an option.
    """
    obs, mask, order = observe(row)
    kinds = obs[0, : SLOTS * SLOT_KINDS].reshape(SLOTS, SLOT_KINDS).argmax(-1)  # 0: cleared
    real = {0: 0}
    for base in (PLACE, FLIP):
        for i in np.flatnonzero(kinds):
            real[base + int(i)] = base + int(order[0, i])
    move = next(m for m in real if to_action(real[m], inner) == played)
    while move > 0 and _place(move) % 3 > 0 and kinds[_place(move)] == kinds[_place(move) - 1]:
        move -= 1
    options = np.flatnonzero(mask[0]).tolist()
    if move not in options:  # legal but never offered to the network
        options.append(move)
    return [real[m] for m in options], options.index(move)


def _place(move: int) -> int:
    return move - (FLIP if move >= FLIP else PLACE)


def judge(
    inner: Any,
    played: int,
    totals: tuple[int, int] = (0, 0),
    sims: tuple[int, int] = (100, 400),
    seed: int = 0,
    keep: int = 3,
    net: Any = None,
    table: np.ndarray | None = None,
) -> tuple[int, float, float]:
    """The best action in this ``SkyjoState``, what ``played`` costs against it, and the margin."""
    net = load_net() if net is None else net
    table = load_table() if table is None else table
    row = to_row(inner, totals)
    moves, index = _options(inner, row, played)
    first = simulate(row, moves, sims[0], 2 * seed, net, table).mean(1)
    close = [int(i) for i in np.argsort(-first)[:keep]]
    if close[0] == index:
        return played, 0.0, 0.0
    if index not in close:
        close.append(index)
    values = simulate(row, [moves[i] for i in close], sims[1], 2 * seed + 1, net, table)
    # The best option pools both batches; the cost is measured on the second one alone.
    n, m = sims
    pooled = (first[close] * n + values.mean(1) * m) / (n + m)
    best, mine = int(pooled.argmax()), close.index(index)
    if best == mine:
        return played, 0.0, 0.0
    gap = values[best] - values[mine]
    return to_action(moves[close[best]], inner), float(gap.mean()), float(1.96 * gap.std() / m**0.5)


def describe(action: int, inner: Any) -> str:
    move = sk.decode(action)
    if move.kind == sk.ActionKind.DRAW_DECK:
        return "draw from the deck"
    grid, slot = inner._grids[inner._current_player_index], move.slot
    where = f"row {slot // grid.num_columns + 1}, column {slot % grid.num_columns + 1}"
    if move.kind == sk.ActionKind.DISCARD_AND_FLIP:
        return f"discard it, turn up {where}"
    card = str(grid.value(slot)) if grid.is_face_up(slot) else "face-down card"
    verb = "keep it" if move.kind == sk.ActionKind.REPLACE_FROM_HAND else "take the discard"
    return f"{verb}, replacing the {card} in {where}"


def review(inner: Any, totals: tuple[int, int] = (0, 0), **options: Any) -> list[Decision]:
    """Every decision of a round (finished or not) after the starting reveals, in order."""
    state = inner.get_game().new_initial_state()
    out: list[Decision] = []
    turns = [0, 0]
    for number, action in enumerate(inner.history()):
        seat = state.current_player()
        if seat >= 0 and sk.decode(action).kind != sk.ActionKind.REVEAL_INITIAL:
            drawn = state._drawn_card
            turns[seat] += drawn is None
            best, cost, margin = judge(state, action, totals, seed=number, **options)
            out.append(
                Decision(
                    turn=turns[seat],
                    seat=seat,
                    situation=(
                        f"the discard is {state._discard_pile[-1]}"
                        if drawn is None
                        else f"drew {drawn}"
                    ),
                    played=describe(action, state),
                    best=describe(best, state),
                    cost=cost,
                    margin=margin,
                )
            )
        state.apply_action(action)
    return out
