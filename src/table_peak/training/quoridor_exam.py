"""Grade a small-board Quoridor player against perfect play."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from table_peak.games.quoridor import fast
from table_peak.games.quoridor.solver import DRAW, Solution

Player = Callable[[np.ndarray], np.ndarray]  # states -> one move each


def legal_actions(s: np.ndarray) -> np.ndarray:
    mask = np.empty(fast.MAX_ACTIONS, dtype=np.bool_)
    fast.legal_mask(s, mask)
    return np.flatnonzero(mask)


def move_values(solution: Solution, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Legal moves and, for each, the plies to a forced win (> 0) or loss (< 0); 0 is a draw."""
    actions = legal_actions(s)
    out = np.empty(len(actions), dtype=np.int64)
    for i, action in enumerate(actions):
        child = s.copy()
        fast.apply(child, action)
        if child[fast.WINNER] >= 0:
            out[i] = 1
            continue
        v = solution.value(child)
        out[i] = 0 if v == DRAW else (v + 1 if v % 2 == 0 else -(v + 1))
    return actions, out


def perfect_player(solution: Solution, rng: np.random.Generator) -> Player:
    """Wins as fast as possible, else draws, else holds out as long as possible."""

    def play(states: np.ndarray) -> np.ndarray:
        moves = np.empty(len(states), dtype=np.int64)
        for i, s in enumerate(states):
            actions, plies = move_values(solution, s)
            rank = np.where(plies == 0, 0.0, 1.0 / np.where(plies == 0, 1, plies))
            moves[i] = rng.choice(actions[rank == rank.max()])
        return moves

    return play


def _varied_position(
    size: int, walls: int, plies: int, rng: np.random.Generator
) -> np.ndarray | None:
    """A position reached by a mix of walking to the goal and random moves."""
    s: np.ndarray = fast.new_games(1, size, walls)[0]
    dist = np.empty(fast.MAX_CELLS, dtype=np.int16)
    for _ in range(plies):
        actions = legal_actions(s)
        if rng.random() < 0.5:
            fast.distances(s, s[fast.CURRENT], dist)
            steps = actions[actions < size * size]
            action = steps[np.argmin(dist[steps])]
        else:
            action = rng.choice(actions)
        fast.apply(s, action)
        if s[fast.WINNER] >= 0:
            return None
    return s


@dataclass
class Exam:
    """Won positions where at least one legal move throws the win away."""

    states: np.ndarray
    keeps_win: np.ndarray  # [position, action]
    guess: float  # success rate of picking a legal move at random

    def mistakes(self, moves: np.ndarray) -> float:
        return 1.0 - float(self.keeps_win[np.arange(len(moves)), moves].mean())


def make_exam(solution: Solution, count: int, seed: int = 0) -> Exam:
    rng = np.random.default_rng(seed)
    states: list[np.ndarray] = []
    seen: set[bytes] = set()
    keeps = np.zeros((count, fast.MAX_ACTIONS), dtype=np.bool_)
    guess = 0.0
    while len(states) < count:
        s = _varied_position(solution.size, solution.walls, int(rng.integers(0, 14)), rng)
        if s is None:
            continue
        key = s[: fast.PLY].tobytes() + s[fast.OPEN :].tobytes()
        if key in seen:
            continue
        actions, plies = move_values(solution, s)
        good = plies > 0
        if not good.any() or good.all():
            continue
        seen.add(key)
        keeps[len(states), actions[good]] = True
        guess += good.mean() / count
        states.append(s)
    return Exam(np.stack(states), keeps, guess)


def conversion(player: Player, solution: Solution, games: int, max_plies: int, seed: int) -> float:
    """How often ``player`` wins from won openings against a perfect opponent."""
    rng = np.random.default_rng(seed)
    opponent = perfect_player(solution, rng)
    starts: list[np.ndarray] = []
    while len(starts) < games:
        s = _varied_position(solution.size, solution.walls, int(rng.integers(0, 5)), rng)
        if s is not None and solution.value(s) % 2 == 1:
            starts.append(s)
    states = np.stack(starts)
    states[:, fast.PLY] = 0
    seats = states[:, fast.CURRENT].copy()
    ours = True
    while True:
        live = np.flatnonzero((states[:, fast.WINNER] < 0) & (states[:, fast.PLY] < max_plies))
        if not len(live):
            break
        moves = (player if ours else opponent)(states[live])
        for g, action in zip(live, moves, strict=True):
            fast.apply(states[g], action)
        ours = not ours
    return float((states[:, fast.WINNER] == seats).mean())
