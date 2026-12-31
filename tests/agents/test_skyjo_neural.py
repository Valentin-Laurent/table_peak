"""The trained agent must see on the reference engine what it saw in training."""

import random
from typing import Any

import numpy as np
import pyspiel  # type: ignore[import-not-found]
import pytest

from table_peak.agents.random import RandomAgent
from table_peak.agents.skyjo_neural import SkyjoNeuralAgent, to_row
from table_peak.games.skyjo import SkyjoGameWrapper, fast
from table_peak.games.skyjo import actions as ref
from table_peak.training.skyjo_env import OBS_SIZE, encode_batch
from tests.games.skyjo.test_fast import _ref_slot


def _observe(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    obs = np.zeros((1, OBS_SIZE), dtype=np.float32)
    mask = np.zeros((1, fast.NUM_ACTIONS), dtype=np.bool_)
    encode_batch(row[None], obs, mask, np.zeros((1, fast.SLOTS), dtype=np.int64))
    return obs, mask


def test_observations_match_the_simulator() -> None:
    cleared = 0
    for seed in range(30):
        pick = random.Random(seed)
        states, rngs = fast.new_games([seed])
        s, rng = states[0], rngs[0]
        if s[fast.PILE_SIZE] > 1:
            continue
        s[fast.TOTAL : fast.TOTAL + 2] = 31, 57
        state = pyspiel.load_game("skyjo").new_initial_state()
        for i in range(12):
            for p in range(2):
                state.apply_action(int(s[fast.VAL + p * 12 + i]) + 2)
        state.apply_action(int(s[fast.PILE]) + 2)
        for _ in range(2):
            state.apply_action(ref.encode_reveal_initial(0, 1))
        while s[fast.PHASE] != fast.ROUND_OVER:
            row = to_row(state, (31, 57))
            for a, b in zip(_observe(s), _observe(row), strict=True):
                np.testing.assert_array_equal(a, b)
            cleared += bool((s[fast.STATUS : fast.STATUS + 24] == fast.GONE).any())
            action = pick.choice([a for a in range(25) if fast.is_legal(s, a)])
            phase, player = s[fast.PHASE], s[fast.CURRENT]
            slot = _ref_slot(s, player, (action - 1) % 12) if action else 0
            fast.step(s, action, rng)
            if action == 0:
                state.apply_action(ref.encode_draw_deck())
                state.apply_action(int(s[fast.CARD]) + 2)
            elif action >= fast.FLIP:
                state.apply_action(ref.encode_discard_and_flip(slot))
            elif phase == fast.TURN:
                state.apply_action(ref.encode_take_discard_and_replace(slot))
            else:
                state.apply_action(ref.encode_replace_from_hand(slot))
    assert cleared > 0  # the interesting case: slots are renumbered there


def _round(seed: int, agents: list[Any]) -> dict[int, int]:
    state = SkyjoGameWrapper(seed=seed).new_initial_state()
    while not state.is_terminal:
        action = agents[state.current_player].act(state)
        assert action in state.legal_actions()
        state = state.apply_action(action)
    scores: dict[int, int] = state.inner.round_scores()
    return scores


def test_wins_nearly_every_round_against_random() -> None:
    mine, theirs = [], []
    for seed in range(12):
        seat = seed % 2
        agents: list[Any] = [RandomAgent(random.Random(seed))] * 2
        agents[seat] = SkyjoNeuralAgent()
        scores = _round(seed, agents)
        mine.append(scores[seat])
        theirs.append(scores[1 - seat])
    assert sum(a < b for a, b in zip(mine, theirs, strict=True)) >= 11
    assert np.mean(mine) < 25 < 40 < np.mean(theirs)


def test_plays_two_player_games_only() -> None:
    state = SkyjoGameWrapper(num_players=3).new_initial_state()
    for _ in range(3):
        state = state.apply_action(ref.encode_reveal_initial(0, 1))
    with pytest.raises(ValueError, match="two-player"):
        SkyjoNeuralAgent().act(state)
