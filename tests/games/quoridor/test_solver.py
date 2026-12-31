"""The solver's values must agree with one another under the simulator's own legal moves."""

import numpy as np
import pytest

from table_peak.games.quoridor import fast, solver


def _expected(solution: solver.Solution | solver.LateSolution, s: np.ndarray) -> int:
    """Value of ``s`` worked out from its successors."""
    mask = np.empty(fast.MAX_ACTIONS, dtype=np.bool_)
    fast.legal_mask(s, mask)
    replies = []
    for action in np.flatnonzero(mask):
        child = s.copy()
        fast.apply(child, action)
        if child[fast.WINNER] >= 0:
            return 1
        replies.append(solution.value(child))
    assert solver.NONE not in replies
    lost = [v for v in replies if v != solver.DRAW and v % 2 == 0]
    if lost:
        return min(lost) + 1
    return solver.DRAW if solver.DRAW in replies else max(replies) + 1


@pytest.mark.parametrize(("size", "walls"), [(3, 1), (3, 2), (5, 1), (5, 2)])
def test_every_value_follows_from_its_successors(size: int, walls: int) -> None:
    solution = solver.solve(size, walls)
    rng = np.random.default_rng(0)
    mask = np.empty(fast.MAX_ACTIONS, dtype=np.bool_)
    for _ in range(60):
        s = fast.new_games(1, size, walls)[0]
        while s[fast.WINNER] < 0 and s[fast.PLY] < 40:
            assert solution.value(s) == _expected(solution, s)
            fast.legal_mask(s, mask)
            fast.apply(s, rng.choice(np.flatnonzero(mask)))


def test_configuration_count() -> None:
    # Independent count by Grant Slatton (grantslatton.com/solving-quoridor).
    assert sum(len(codes) for codes in solver.layers(5, 16)) == 2_532_560


@pytest.mark.parametrize(("size", "walls"), [(3, 0), (3, 3), (5, 0), (5, 1), (5, 2)])
def test_second_player_wins_with_few_walls(size: int, walls: int) -> None:
    value = solver.solve(size, walls).value(fast.new_games(1, size, walls)[0])
    assert value != solver.DRAW
    assert value % 2 == 0


def _late_position(size: int, walls: int, left: int, seed: int) -> np.ndarray:
    """A position with ``left`` walls still in hand, from wall-heavy random play."""
    rng = np.random.default_rng(seed)
    mask = np.empty(fast.MAX_ACTIONS, dtype=np.bool_)
    s: np.ndarray = fast.new_games(1, size, walls)[0]
    while s[fast.WALLS_LEFT] + s[fast.WALLS_LEFT + 1] > left:
        fast.legal_mask(s, mask)
        legal = np.flatnonzero(mask)
        placing = legal[legal >= size * size]
        fast.apply(s, rng.choice(placing if len(placing) else legal))
        assert s[fast.WINNER] < 0
    return s


@pytest.mark.parametrize(("size", "walls", "left"), [(5, 2, 2), (7, 3, 1), (7, 4, 2), (9, 10, 1)])
def test_late_values_follow_from_their_successors(size: int, walls: int, left: int) -> None:
    base = _late_position(size, walls, left, seed=1)
    solution = solver.solve_late(base)
    rng = np.random.default_rng(0)
    mask = np.empty(fast.MAX_ACTIONS, dtype=np.bool_)
    for _ in range(20):
        s = base.copy()
        while s[fast.WINNER] < 0 and s[fast.PLY] < base[fast.PLY] + 30:
            assert solution.value(s) == _expected(solution, s)
            fast.legal_mask(s, mask)
            fast.apply(s, rng.choice(np.flatnonzero(mask)))


def test_late_solution_agrees_with_the_whole_game() -> None:
    whole = solver.solve(5, 2)
    base = _late_position(5, 2, 2, seed=3)
    late = solver.solve_late(base)
    for a in range(25):
        for b in range(25):
            for player in (0, 1):
                s = base.copy()
                s[fast.PAWN], s[fast.PAWN + 1], s[fast.CURRENT] = a, b, player
                assert late.value(s) == whole.value(s)
