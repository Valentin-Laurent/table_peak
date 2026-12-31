"""The measures behind the strategy report, on positions small enough to check by eye."""

import numpy as np
import pytest

from table_peak.analysis import quoridor_habits as habits
from table_peak.analysis import quoridor_rules as rules
from table_peak.analysis.quoridor_games import COLUMNS, describe, openings, play, retreat, steps
from table_peak.games.quoridor import fast
from table_peak.training.quoridor_exam import path_evaluator


def square(name: str) -> int:
    return "abcdefghi".index(name[0]) + 9 * (int(name[1]) - 1)


def wall(name: str) -> int:
    anchor = "abcdefgh".index(name[0]) + 8 * (int(name[1]) - 1)
    return 81 + anchor + (64 if name[2] == "v" else 0)


def position(first: str, second: str, walls: str, turn: int) -> np.ndarray:
    s: np.ndarray = fast.new_games(1)[0]
    for name in walls.split():
        fast.apply(s, wall(name))
    s[fast.PAWN], s[fast.PAWN + 1] = square(first), square(second)
    s[fast.CURRENT] = turn
    return s


@pytest.fixture
def pocket() -> np.ndarray:
    """The first player stands on row 3, closed ahead and on the left; g2v closes the right."""
    return position("f3", "e8", "a1h c1h c2v d3h f3h", 1)


def test_vertical_wall_on_the_third_row_costs_two_steps_back(pocket: np.ndarray) -> None:
    facts = dict(zip(COLUMNS, describe(pocket[None], np.array([wall("g2v")]))[0], strict=True))
    assert facts["kind"] == 2
    assert facts["their_row"] == 3
    assert (facts["their_steps"], facts["their_steps_after"]) == (8, 12)
    assert (facts["their_retreat"], facts["their_retreat_after"]) == (0, 2)
    assert facts["their_risk"] >= 4


def test_nothing_to_retreat_from_on_an_empty_board() -> None:
    s = fast.new_games(1)[0]
    assert steps(s, 0) == steps(s, 1) == 8
    assert retreat(s, 0) == retreat(s, 1) == 0


def test_bans_apply_to_the_right_moves(pocket: np.ndarray) -> None:
    moves = np.array([wall("g2v"), wall("a8h"), wall("a1v"), square("e7"), square("e9")])
    facts = describe(np.repeat(pocket[None], len(moves), 0), moves)

    def banned(name: str) -> list[bool]:
        return list(habits.HABITS[name](pocket, moves, facts))

    assert banned("no wall before row 4") == [True, True, True, False, False]
    assert banned("no wall before row 3") == [False] * 5
    assert banned("no vertical walls") == [True, False, True, False, False]
    assert banned("no fence at home") == [False, True, False, False, False]
    assert banned("no walls that add no step") == [False, True, True, False, False]
    assert banned("no sideways or backward step") == [False, False, False, False, True]


def test_restricted_player_never_breaks_its_rule() -> None:
    start = openings(4, 5, 2, np.random.default_rng(0))
    data = play(path_evaluator, start, 8, 60, seed=0)
    policy = np.random.default_rng(1).random((len(data["moves"]), fast.MAX_ACTIONS))
    ban = habits.HABITS["no vertical walls"]
    out = habits.restricted_moves(
        data["states"], data["moves"], policy, ban, np.random.default_rng(2)
    )
    assert not (describe(data["states"], out)[:, 14] == 2).any()


def test_no_restriction_is_an_even_match() -> None:
    start = openings(4, 5, 2, np.random.default_rng(0))
    points, overruled = habits.contest(path_evaluator, 0.0, start, 8, 60, seed=0)
    assert overruled == 0
    assert points.mean() == 0.5


def test_fit_recovers_an_exchange_rate() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20_000, 2))
    won = rng.random(len(x)) < 1 / (1 + np.exp(-(x @ np.array([0.4, 0.8]))))
    assert rules.fit(x, won.astype(float)) == pytest.approx([0.4, 0.8], abs=0.06)
