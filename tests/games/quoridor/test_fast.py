"""The fast simulator must follow the pyspiel engine move for move."""

import random

import numpy as np
import pytest

from table_peak.games.quoridor import fast
from table_peak.games.quoridor.game import QuoridorGame


def _legal(s) -> list[int]:
    mask = np.empty(fast.MAX_ACTIONS, dtype=np.bool_)
    fast.legal_mask(s, mask)
    return np.flatnonzero(mask).tolist()


@pytest.mark.parametrize("wall_share", [0.1, 0.5, 0.95])
@pytest.mark.parametrize("seed", range(2))
def test_matches_reference_engine(seed: int, wall_share: float) -> None:
    """Random games, from few walls (races and jumps) to many (tight path conditions)."""
    pick = random.Random(seed)
    state = QuoridorGame().new_initial_state()
    s = fast.new_games(1)[0]
    for _ in range(120):
        legal = state.legal_actions()
        assert _legal(s) == legal
        if state.is_terminal():
            break
        walls = [a for a in legal if a >= 81]
        moves = [a for a in legal if a < 81]
        action = pick.choice(walls if walls and pick.random() < wall_share else moves)
        state.apply_action(action)
        fast.apply(s, action)
        assert s[fast.WINNER] == (-1 if state._winner is None else state._winner)
        if state._winner is None:
            assert s[fast.CURRENT] == state.current_player()
        assert [s[fast.WALLS_LEFT], s[fast.WALLS_LEFT + 1]] == list(state._walls_remaining.values())


def test_perft_of_the_opening() -> None:
    # 3 pawn moves + 128 walls; the second count is the reference engine's.
    s = fast.new_games(1)[0]
    assert fast.perft(s, 1) == 131
    expected = 0
    for action in _legal(s):
        state = QuoridorGame().new_initial_state()
        state.apply_action(action)
        expected += len(state.legal_actions())
    assert fast.perft(s, 2) == expected


@pytest.mark.parametrize(("size", "walls"), [(3, 1), (5, 3), (7, 5)])
def test_small_boards_play_to_a_win(size: int, walls: int) -> None:
    states = fast.new_games(50, size, walls)
    fast.random_games(states, 0, 5000)
    assert (states[:, fast.WINNER] >= 0).all()
    assert (states[:, fast.WALLS_LEFT : fast.WALLS_LEFT + 2] >= 0).all()


def test_rejects_unsupported_sizes() -> None:
    with pytest.raises(ValueError, match="odd"):
        fast.new_games(1, 6)
