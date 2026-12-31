"""The solver's values must agree with one another under the simulator's own legal moves."""

import numpy as np
import pytest

from table_peak.games.quoridor import fast, solver


def _expected(solution: solver.Solution, s: np.ndarray) -> int:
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
