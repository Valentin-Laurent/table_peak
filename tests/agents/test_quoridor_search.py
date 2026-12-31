import numpy as np
import pytest

from table_peak.agents import quoridor_search as qs
from table_peak.games.quoridor import fast


def _uniform(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    size = planes.shape[-1]
    return np.zeros((len(planes), qs.num_actions(size))), np.zeros(len(planes))


def _play(actions: list[int], size: int = 5, walls: int = 3) -> np.ndarray:
    s: np.ndarray = fast.new_games(1, size, walls)[0]
    for action in actions:
        fast.apply(s, action)
    return s


def _encoded(s: np.ndarray) -> np.ndarray:
    planes = np.empty((qs.PLANES, s[fast.SIZE], s[fast.SIZE]), dtype=np.float32)
    qs.encode(s, planes)
    return planes


def test_both_players_see_the_board_the_same_way() -> None:
    """A position and its half with colours swapped and rows flipped must look identical."""
    turn = qs.turn_actions(5)
    first = _play([7, 17, 25 + 5, 25 + 16 + 2])  # player 0 to move
    pass_and_swap = _play([7, 17, 25 + 5, 25 + 16 + 2])
    pass_and_swap[fast.CURRENT] = 1
    pass_and_swap[fast.PAWN] = turn[first[fast.PAWN + 1]]
    pass_and_swap[fast.PAWN + 1] = turn[first[fast.PAWN]]
    pass_and_swap[fast.WALL : fast.WALL + 16] = first[fast.WALL : fast.WALL + 16][turn[25:41] - 25]
    for cell in range(25):
        bits = int(first[fast.OPEN + turn[cell]])
        pass_and_swap[fast.OPEN + cell] = (bits & 12) | (bits & 1) << 1 | (bits & 2) >> 1
    np.testing.assert_array_equal(_encoded(first), _encoded(pass_and_swap))


def test_mirrored_positions_mirror_their_encoding() -> None:
    mirror = qs.mirror_actions(5)
    actions = [7, 17, 25 + 5, 25 + 16 + 2, 8]
    plain = _encoded(_play(actions))
    mirrored = _encoded(_play([int(mirror[a]) for a in actions]))
    np.testing.assert_array_equal(qs.mirror_planes(plain[None])[0], mirrored)


@pytest.mark.parametrize("sims", [1, 7, 32, 100])
@pytest.mark.parametrize("considered", [1, 4, 16])
def test_schedule_spends_every_simulation(sims: int, considered: int) -> None:
    assert len(qs.visit_schedule(considered, sims)) == sims


@pytest.mark.parametrize("black", [False, True])
def test_takes_a_win_and_moves_are_legal(black: bool) -> None:
    # Player 0 on row 3 of 5, or player 1 on row 1, one step from the goal.
    s = _play([7, 17, 12, 16, 11, 21, 15 + 1] if not black else [7, 17, 8, 12, 9, 7])
    s[fast.CURRENT] = int(black)
    moves, policy, values = qs.search(np.stack([s]), _uniform, 64, 100, considered=64)
    child = s.copy()
    fast.apply(child, moves[0])
    assert child[fast.WINNER] == int(black)
    assert values[0] > 0
    mask = np.empty(fast.MAX_ACTIONS, dtype=np.bool_)
    fast.legal_mask(s, mask)
    assert policy[0][~mask[: policy.shape[1]]].sum() == 0
    assert policy[0].sum() == pytest.approx(1)


def test_cache_changes_nothing_but_the_work() -> None:
    asked = []
    weights = np.random.default_rng(0).normal(size=(qs.PLANES * 25, qs.num_actions(5)))

    def fake_net(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        asked.append(len(planes))
        flat = planes.reshape(len(planes), -1)
        return flat @ weights, np.tanh(flat @ weights[:, 0])

    roots = np.stack([_play([]), _play([7]), _play([7, 17]), _play([])])
    plain = qs.search(roots, fake_net, 32, 100)
    work = sum(asked)
    asked.clear()
    cached = qs.search(roots, qs.cached(fake_net), 32, 100)
    for a, b in zip(plain, cached, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5)
    assert sum(asked) < work


def test_games_cut_short_go_to_the_player_ahead() -> None:
    # Player 0 needs 3 more steps, player 1 needs 4; the search may look only one move ahead.
    s = _play([7, 17, 6, 16], walls=0)
    _, _, values = qs.search(np.stack([s]), _uniform, 16, int(s[fast.PLY]) + 1)
    assert fast.leader(s) == 0
    assert values[0] > 0
