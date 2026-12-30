"""The fast simulator must follow the pyspiel engine move for move."""

import random

import numpy as np
import pyspiel  # type: ignore[import-not-found]
import pytest

from table_peak.games.skyjo import actions as ref
from table_peak.games.skyjo import fast


def _ref_slot(s, player: int, slot: int) -> int:
    """The reference engine renumbers slots when a column goes; the fast one does not."""
    status = s[fast.STATUS + player * 12 : fast.STATUS + player * 12 + 12]
    left = [c for c in range(4) if status[c] != fast.GONE]
    return (slot // 4) * len(left) + left.index(slot % 4)


def _check_same(s, state) -> None:
    for p in range(s[fast.PLAYERS]):
        values = s[fast.VAL + p * 12 : fast.VAL + p * 12 + 12]
        status = s[fast.STATUS + p * 12 : fast.STATUS + p * 12 + 12]
        kept = [i for i in range(12) if status[i] != fast.GONE]
        grid = state._grids[p]
        assert [int(values[i]) for i in kept] == list(grid._values)
        assert [bool(status[i] == fast.UP) for i in kept] == list(grid._face_up)
    if s[fast.PHASE] != fast.ROUND_OVER:
        assert s[fast.CURRENT] == state._current_player_index
        pile = s[fast.PILE : fast.PILE + s[fast.PILE_SIZE]]
        assert pile.tolist() == state._discard_pile
        deck = s[fast.DECK : fast.DECK + s[fast.DECK_LEFT]]
        assert sorted(deck.tolist()) == sorted(state._remaining_deck_counts.elements())


def _play_round(seed: int, players: int, always_draw: bool) -> bool:
    """Play one round in both engines. Returns whether the deck ran out."""
    pick = random.Random(seed)
    states, rngs = fast.new_games([seed], players)
    s, rng = states[0], rngs[0]
    if s[fast.PILE_SIZE] > 1:  # tie for the start: the reference draws those cards itself
        return False
    state = pyspiel.load_game("skyjo", {"num_players": players}).new_initial_state()
    for i in range(12):
        for p in range(players):
            state.apply_action(int(s[fast.VAL + p * 12 + i]) + 2)
    state.apply_action(int(s[fast.PILE]) + 2)
    for _ in range(players):
        state.apply_action(ref.encode_reveal_initial(0, 1))
    refilled = False
    while s[fast.PHASE] != fast.ROUND_OVER:
        _check_same(s, state)
        legal = [a for a in range(fast.NUM_ACTIONS) if fast.is_legal(s, a)]
        assert len(legal) == len(state.legal_actions())
        # Re-placing face-up cards for ever is what empties the deck.
        player = s[fast.CURRENT]
        up = [
            a
            for a in legal
            if 1 <= a < fast.FLIP and s[fast.STATUS + player * 12 + a - 1] == fast.UP
        ]
        long_game = always_draw and s[fast.TURNS] < 200
        action = (0 if 0 in legal else pick.choice(up)) if long_game else pick.choice(legal)
        phase = s[fast.PHASE]
        if action > 0:
            slot = _ref_slot(s, player, (action - 1) % 12)
        refilled = refilled or (action == 0 and s[fast.DECK_LEFT] == 0)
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
    assert state.is_terminal()
    _check_same(s, state)
    scores = state.round_scores()
    assert s[fast.SCORE : fast.SCORE + players].tolist() == [scores[p] for p in range(players)]
    return refilled


@pytest.mark.parametrize("players", [2, 3, 5, 8])
def test_matches_reference_engine(players: int) -> None:
    for seed in range(60):
        _play_round(seed, players, always_draw=False)


def test_matches_reference_engine_when_the_deck_runs_out() -> None:
    assert any([_play_round(seed, 3, always_draw=True) for seed in range(10)])


def test_equal_seeds_deal_equal_cards_and_different_seeds_do_not() -> None:
    a, _ = fast.new_games([1, 1, 2])
    assert (a[0] == a[1]).all()
    assert (a[0] != a[2]).any()


def test_deal_is_uniform() -> None:
    states, _ = fast.new_games(np.arange(40_000))
    first = states[:, fast.VAL + 5]
    share = np.array([(first == v).mean() for v in range(-2, 13)])
    assert np.abs(share - fast.COUNTS / 150).max() < 0.005


def test_unseen_counts_are_the_cards_nobody_sees() -> None:
    states, _ = fast.new_games([3])
    out = np.zeros(15, dtype=np.int64)
    fast.unseen_counts(states[0], out)
    assert out.sum() == 150 - 4 - states[0, fast.PILE_SIZE]


def test_ender_of_a_round_starts_the_next_and_totals_carry_over() -> None:
    states, rngs = fast.new_games([4])
    s, rng = states[0], rngs[0]
    pick = random.Random(0)
    while s[fast.PHASE] != fast.ROUND_OVER:
        fast.step(s, pick.choice([a for a in range(25) if fast.is_legal(s, a)]), rng)
    ender, scores = s[fast.ENDER], s[fast.SCORE : fast.SCORE + 2].copy()
    fast.next_round(s, rng)
    assert s[fast.CURRENT] == ender
    assert (s[fast.TOTAL : fast.TOTAL + 2] == scores).all()
