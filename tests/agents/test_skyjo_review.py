"""Reviews must find real mistakes, and not blame luck or equivalent moves."""

import random
from typing import Any

import numpy as np
import pytest

from table_peak.agents.random import RandomAgent
from table_peak.agents.skyjo_neural import SkyjoNeuralAgent, load_net, load_table, to_row
from table_peak.agents.skyjo_review import _options, _reshuffle, judge, review, simulate
from table_peak.games.skyjo import SkyjoGameWrapper, fast
from table_peak.games.skyjo import actions as ref

SIMS = (30, 80)


def _play(seed: int, agents: list[Any], turns: int = 10_000) -> Any:
    state = SkyjoGameWrapper(seed=seed).new_initial_state()
    while not state.is_terminal and turns:
        state = state.apply_action(agents[state.current_player].act(state))
        turns -= 1
    return state.inner


def test_reshuffle_changes_only_what_nobody_can_see() -> None:
    row = to_row(_play(3, [SkyjoNeuralAgent()] * 2, turns=12))
    states = np.tile(row, (200, 1))
    _reshuffle(states, np.arange(1, 201, dtype=np.uint64)[:, None] * np.uint64(2**40 + 7))
    hidden = np.flatnonzero(row[fast.STATUS : fast.STATUS + 24] == fast.HIDDEN)
    unseen = np.concatenate([fast.VAL + hidden, fast.DECK + np.arange(row[fast.DECK_LEFT])])
    seen = np.setdiff1d(np.arange(len(row)), unseen)
    assert (states[:, seen] == row[seen]).all()
    assert (np.sort(states[:, unseen], 1) == np.sort(row[unseen])).all()
    assert (states[:, unseen[0]] != row[unseen[0]]).mean() > 0.7


def test_every_legal_move_maps_to_an_equivalent_option() -> None:
    for turns in (4, 9, 15, 20):
        inner = _play(5, [SkyjoNeuralAgent()] * 2, turns)
        row = to_row(inner)
        grid = inner._grids[inner._current_player_index]
        for action in inner.legal_actions():
            options, index = _options(inner, row, action)
            assert fast.is_legal(row, options[index])
            if ref.decode(action).kind == ref.ActionKind.DRAW_DECK:
                assert options[index] == 0
                continue
            slot = ref.decode(action).slot
            assert slot is not None
            place = (options[index] - 1) % 12
            at = int(row[fast.CURRENT]) * 12 + place
            assert place % 4 == slot % grid.num_columns  # same column, and the same card there
            assert (row[fast.STATUS + at] == fast.UP) == grid.is_face_up(slot)
            if grid.is_face_up(slot):
                assert row[fast.VAL + at] == grid.value(slot)


def test_a_blunder_costs_and_the_best_move_does_not() -> None:
    # Seed and turn chosen for a high discard: putting it on a face-down card is a blunder.
    inner = _play(1, [SkyjoNeuralAgent()] * 2, turns=3)
    assert inner._drawn_card is None
    options = []
    for action in inner.legal_actions():
        best, cost, margin = judge(inner, action, sims=SIMS)
        options.append((cost, action))
        assert cost >= -2 * margin  # noise can put the preferred move slightly behind
        assert (best == action) == (cost == 0.0 and margin == 0.0)
    assert min(options)[0] <= 0.0
    assert max(options)[0] > 0.03


def test_simulated_win_chances_are_fair_and_repeatable() -> None:
    row = to_row(_play(2, [SkyjoNeuralAgent()] * 2, turns=2))
    a = simulate(row, [0], 300, 4, load_net(), load_table())
    b = simulate(row, [0], 300, 4, load_net(), load_table())
    assert (a == b).all()
    assert 0.3 < a.mean() < 0.7  # early in the first round


def test_review_tells_random_play_from_the_trained_agent() -> None:
    inner = _play(1, [RandomAgent(random.Random(1)), SkyjoNeuralAgent()])
    decisions = review(inner, sims=SIMS)
    costs = [np.mean([d.cost for d in decisions if d.seat == p]) for p in (0, 1)]
    # Over 24 rounds: 0.035 for random play, 0.002 for the agent, but one round can reach 0.012.
    assert costs[0] > 0.015
    assert costs[1] < costs[0] / 3
    # One entry per decision: everything in the history but the deal, the reveals and the draws.
    players = [step for step in inner.full_history() if step.player >= 0]
    assert len(decisions) == len(players) - 2
    assert decisions[0].turn == 1
    assert "column" in decisions[0].played or "deck" in decisions[0].played


def test_review_of_three_players_is_refused() -> None:
    state = SkyjoGameWrapper(num_players=3).new_initial_state()
    for _ in range(3):
        state = state.apply_action(ref.encode_reveal_initial(0, 1))
    with pytest.raises(ValueError, match="two-player"):
        judge(state.inner, state.legal_actions()[0])
