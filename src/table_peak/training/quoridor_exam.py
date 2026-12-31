"""Grade a Quoridor player against perfect play: everywhere on 5x5, late in the game above."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from table_peak.agents import quoridor_search as qs
from table_peak.games.quoridor import fast
from table_peak.games.quoridor.solver import DRAW, NONE, LateSolution, Solution, solve_late

Player = Callable[[np.ndarray], np.ndarray]  # states -> one move each


def legal_actions(s: np.ndarray) -> np.ndarray:
    mask = np.empty(fast.MAX_ACTIONS, dtype=np.bool_)
    fast.legal_mask(s, mask)
    return np.flatnonzero(mask)


def move_values(solution: Solution | LateSolution, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


def make_late_exam(
    size: int, walls: int, boards: int, per_board: int = 10, left: int = 2, seed: int = 0
) -> Exam:
    """Like ``make_exam``, on positions with ``left`` walls in hand and the pawns anywhere."""
    rng = np.random.default_rng(seed)
    states: list[np.ndarray] = []
    keeps: list[np.ndarray] = []
    guess = []
    while len(states) < boards * per_board:
        base = _varied_position(size, walls, int(rng.integers(2 * walls - left, 8 * walls)), rng)
        if base is None or base[fast.WALLS_LEFT] + base[fast.WALLS_LEFT + 1] != left:
            continue
        solution = solve_late(base)
        found = 0
        for _ in range(20 * per_board):
            s = base.copy()
            s[fast.PAWN : fast.PAWN + 2] = rng.integers(0, size * size, 2)
            s[fast.CURRENT] = rng.integers(0, 2)
            value = solution.value(s)
            if value == NONE or value % 2 == 0:
                continue
            actions, plies = move_values(solution, s)
            good = plies > 0
            if good.all():
                continue
            row = np.zeros(fast.MAX_ACTIONS, dtype=np.bool_)
            row[actions[good]] = True
            states.append(s)
            keeps.append(row)
            guess.append(good.mean())
            found += 1
            if found == per_board:
                break
    count = boards * per_board
    return Exam(np.stack(states[:count]), np.stack(keeps[:count]), float(np.mean(guess[:count])))


def shortest_path_player(rng: np.random.Generator) -> Player:
    """Looks one move ahead for the best gap between the two walking distances."""

    def play(states: np.ndarray) -> np.ndarray:
        dist = np.empty(fast.MAX_CELLS, dtype=np.int16)
        moves = np.empty(len(states), dtype=np.int64)
        for i, s in enumerate(states):
            me = int(s[fast.CURRENT])
            actions = legal_actions(s)
            gaps = np.empty(len(actions))
            for k, action in enumerate(actions):
                child = s.copy()
                fast.apply(child, action)
                gap = 0
                for player, sign in ((1 - me, 1), (me, -1)):
                    fast.distances(child, player, dist)
                    gap += sign * int(dist[child[fast.PAWN + player]])
                gaps[k] = np.inf if child[fast.WINNER] >= 0 else gap
            moves[i] = rng.choice(actions[gaps == gaps.max()])
        return moves

    return play


def path_evaluator(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stands in for a network, using only walking distances. Searching with it makes a
    classical opponent: half of the policy goes to steps along a shortest path."""
    count, _, size, _ = planes.shape
    cells = size * size
    pawns = planes[:, :2].reshape(count, 2, cells)
    dist = planes[:, 6:8].reshape(count, 2, cells) * (2 * size)
    mine, theirs = (dist * pawns).sum(axis=2).T
    logits = np.zeros((count, qs.num_actions(size)), dtype=np.float32)
    logits[:, :cells] = np.where(np.abs(dist[:, 0] - mine[:, None] + 1) < 0.5, 4.0, 0.0)
    return logits, np.tanh((theirs - mine + 0.5) / 3)


def search_player(sims: int, max_plies: int) -> Player:
    def play(states: np.ndarray) -> np.ndarray:
        moves, _, _ = qs.search(states, path_evaluator, sims, max_plies)
        return moves

    return play


def match(a: Player, b: Player, size: int, walls: int, pairs: int, max_plies: int) -> float:
    """Points of ``a`` per game (draw = 1/2). Each random opening is played from both seats."""
    rng = np.random.default_rng(0)
    openings: list[np.ndarray] = []
    while len(openings) < pairs:
        s = _varied_position(size, walls, int(rng.integers(0, 5)), rng)
        if s is not None:
            s[fast.PLY] = 0
            openings.append(s)
    states = np.concatenate([np.stack(openings)] * 2)
    seat = np.repeat([0, 1], pairs)  # which player is ``a``
    while True:
        live = (states[:, fast.WINNER] < 0) & (states[:, fast.PLY] < max_plies)
        if not live.any():
            break
        mine = states[:, fast.CURRENT] == seat
        for player, turn in ((a, np.flatnonzero(live & mine)), (b, np.flatnonzero(live & ~mine))):
            if len(turn):
                for g, action in zip(turn, player(states[turn]), strict=True):
                    fast.apply(states[g], action)
    winner = states[:, fast.WINNER]
    return float(np.where(winner < 0, 0.5, winner == seat).mean())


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
