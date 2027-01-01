"""The tools that describe the Skyjo agent's decisions and forbid its habits."""

import numpy as np

from table_peak.agents.skyjo_bots import GREEDY, HEURISTIC, POCKET, duel
from table_peak.agents.skyjo_neural import load_net
from table_peak.analysis import skyjo_habits as habits
from table_peak.games.skyjo import fast

UP, GONE = fast.UP, fast.GONE
F = habits.FIELD


def _position(mine, theirs, card, *, drawn=False, lead=0):
    """Player 0 to move. Grids are 12 values, None for face-down."""
    states, _ = fast.new_games([0])
    s = states[0]
    for p, grid in enumerate((mine, theirs)):
        for i, v in enumerate(grid):
            s[fast.STATUS + 12 * p + i] = fast.HIDDEN if v is None else UP
            s[fast.VAL + 12 * p + i] = 5 if v is None else v
    s[fast.CURRENT], s[fast.PHASE], s[fast.ENDER] = 0, fast.DRAWN if drawn else fast.TURN, -1
    s[fast.PILE + s[fast.PILE_SIZE] - 1] = s[fast.CARD] = card
    s[fast.TOTAL + 1] = lead
    return s


def _look(s, action):
    x = np.zeros(len(habits.LOOK), dtype=np.int64)
    habits._context(s, x)
    habits._look(s, action, x)
    return {name: int(x[i]) for name, i in F.items()}


H = None
MINE = [9, 1, H, 3, 9, H, H, 7, H, H, H, 2]
THEIRS = [8, 0, H, H, 8, H, H, H, H, H, H, H]


def test_look_sees_clears_pairs_and_gifts() -> None:
    s = _position(MINE, THEIRS, 9, lead=12)
    x = _look(s, fast.PLACE + 8)  # the third 9
    assert (x["clears"], x["pairs"], x["covers"], x["needed"]) == (1, 0, habits.NONE, 1)
    assert (x["open_pair"], x["hidden"], x["their_hidden"], x["total_lead"]) == (1, 6, 9, 12)
    x = _look(_position(MINE, THEIRS, 7), fast.PLACE + 3)  # a second 7, over the 3
    assert (x["pairs"], x["clears"], x["covers"], x["leaves"], x["breaks"]) == (1, 0, 3, 3, 0)
    x = _look(_position(MINE, THEIRS, 0), fast.PLACE + 0)  # throws away one of the pair of 9s
    assert (x["breaks"], x["gives"]) == (1, 0)
    x = _look(_position(MINE, THEIRS, 8, drawn=True), fast.FLIP + 2)  # the 8 they wait for
    assert (x["gives"], x["fresh"], x["move"]) == (1, 1, 2)


def test_closing_is_turning_up_the_last_card() -> None:
    mine = [1, 1, 2, 3, 0, 4, 4, 5, 0, 2, 2, H]
    s = _position(mine, THEIRS, 1, drawn=True)
    assert _look(s, fast.FLIP + 11)["closes"] == 1
    assert _look(s, fast.PLACE + 11)["closes"] == 1
    assert _look(s, fast.PLACE + 7)["closes"] == 0
    assert _look(s, fast.PLACE + 7)["lead"] > 100  # tenths of a point


def test_bans_remove_moves_but_never_all() -> None:
    order = np.arange(12)
    s = _position(MINE, THEIRS, 9)
    mask = np.array([fast.is_legal(s, a) for a in range(25)])
    full = mask.copy()
    habits._restrict(s, mask, order, 4, 0)  # never clear
    assert full[fast.PLACE + 8] and not mask[fast.PLACE + 8]
    assert full.sum() - mask.sum() == 1
    only = np.zeros(25, dtype=np.bool_)
    only[fast.PLACE + 8] = True
    habits._restrict(s, only, order, 4, 0)
    assert only.sum() == 1


def test_matches_are_fair_and_bans_cost() -> None:
    net = load_net()
    points, share = habits.match(net, 0, 0, 30)
    assert share == 0 and (points == 0.5).all()  # the same player on the same deals
    points, share = habits.match(net, 4, 0, 200)
    assert 0 < share < 0.1 and points.mean() < 0.4
    _, share = habits.match(net, 0, 0, 100, overrule=0.1)
    assert 0.05 < share < 0.11


def test_the_agent_completes_columns_of_any_card() -> None:
    """It once refused every 8 and above: self-play had never shown it such positions."""
    done = habits.completes(load_net())
    assert min(done[card] for card in range(2, 13)) > 0.7


def test_the_agent_starts_pairs_of_any_card() -> None:
    """Its second blind spot, hidden behind the first: it never paired an 8 or above."""
    assert min(habits.starts_pairs(load_net()).values()) > 0.7


def test_pocket_rules_play_well() -> None:
    assert duel(POCKET, GREEDY, 500)[0].mean() > 0.75
    assert 0.45 < duel(POCKET, HEURISTIC, 2000)[0].mean() < 0.56
