"""Observations, rewards and the win table that the Skyjo trainer relies on."""

import numpy as np

from table_peak.agents.skyjo_bots import GREEDY, HEURISTIC, RANDOM, duel
from table_peak.games.skyjo import fast
from table_peak.training import skyjo_env as env


def _encode(states):
    n = len(states)
    obs = np.zeros((n, env.OBS_SIZE), dtype=np.float32)
    masks = np.zeros((n, fast.NUM_ACTIONS), dtype=np.bool_)
    orders = np.zeros((n, fast.SLOTS), dtype=np.int64)
    env.encode_batch(states, obs, masks, orders)
    return obs, masks, orders


def _table(n=20_000):
    states, rngs = fast.new_games(np.arange(n))
    results = np.zeros((n, 3), dtype=np.int64)
    env.bot_rounds(states, rngs, HEURISTIC, results)
    return env.win_table(results)


def test_moving_cards_around_a_grid_changes_nothing() -> None:
    states, _ = fast.new_games([5])
    swapped = states.copy()
    for base in (fast.VAL, fast.STATUS):
        grid = states[0, base : base + 12].reshape(3, 4)
        swapped[0, base : base + 12] = grid[[2, 0, 1]][:, [3, 1, 0, 2]].reshape(-1)
    a, b = _encode(states), _encode(swapped)
    assert (a[0] == b[0]).all()
    assert (a[1] == b[1]).all()


def test_observation_does_not_leak_hidden_cards() -> None:
    states, _ = fast.new_games([6])
    s = states[0]
    other = states.copy()
    # Swap a face-down card of each grid with cards of the deck.
    for slot, k in ((fast.VAL + 7, 0), (fast.VAL + 12 + 9, 1), (fast.VAL + 11, 2)):
        assert s[slot - fast.VAL + fast.STATUS] == fast.HIDDEN
        other[0, slot], other[0, fast.DECK + k] = s[fast.DECK + k], s[slot]
    assert (other != states).any()
    assert (_encode(states)[0] == _encode(other)[0]).all()


def test_masked_actions_are_legal_and_games_end() -> None:
    pick = np.random.default_rng(0)
    n = 64
    states, rngs = fast.new_games(np.arange(n))
    rewards, dones = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.bool_)
    results = np.zeros((n, 3), dtype=np.int64)
    table = _table(2000)
    finished = 0
    for _ in range(600):
        _, masks, orders = _encode(states)
        actions = np.array([pick.choice(np.flatnonzero(m)) for m in masks])
        for i in range(0, n, 16):
            assert fast.is_legal(states[i], env._real_action(actions[i], orders[i]))
        env.step_batch(states, rngs, actions, orders, table, rewards, dones, results)
        assert (states[:, fast.TURNS] <= env.FORCE_AFTER + 40).all()
        finished += int(dones.sum())
    assert finished > n


def test_win_table_is_fair_and_rewards_being_ahead() -> None:
    table = _table()
    at = -env.LOW
    assert np.allclose(table[:, :, 1] + table[:, :, 0].T, 1)
    assert abs(table[at, at].mean() - 0.5) < 1e-6
    assert table[at, at + 40, 0] > 0.75
    assert table[at, at + 90, 0] > 0.95


def test_win_table_predicts_real_games() -> None:
    """Whole games from 0-0 between equals: the starter's edge must match the table."""
    n = 40_000
    states, rngs = fast.new_games(np.arange(n))
    starts = states[:, fast.CURRENT].copy()
    # A seat that never matches makes the bot play both sides.
    env.advance(states, rngs, HEURISTIC, np.full(n, -1), np.ones(n, dtype=np.bool_))
    totals = states[:, fast.TOTAL : fast.TOTAL + 2]
    mine, other = totals[np.arange(n), starts], totals[np.arange(n), 1 - starts]
    won = np.where(mine < other, 1.0, np.where(mine == other, 0.5, 0.0)).mean()
    assert abs(won - _table()[-env.LOW, -env.LOW, 1]) < 0.015


def test_bots_are_ranked_and_duels_are_fair() -> None:
    assert duel(HEURISTIC, HEURISTIC, 50)[0].mean() == 0.5
    assert duel(GREEDY, RANDOM, 200)[0].mean() > 0.95
    assert duel(HEURISTIC, GREEDY, 500)[0].mean() > 0.75


def test_planted_pairs_keep_the_deck_whole_and_show_every_value() -> None:
    states, rngs = fast.new_games(np.arange(4000))
    before = states.copy()
    planted = np.zeros(len(states), dtype=np.bool_)
    env.plant_pairs(states, rngs, np.ones(len(states), dtype=np.bool_), planted, 0.5)
    assert abs(planted.mean() - 0.5) < 0.05
    assert (states[~planted] == before[~planted]).all()
    pairs = set()
    for s in states[planted]:
        cards = [
            *s[fast.VAL : fast.VAL + 24],
            *s[fast.DECK : fast.DECK + s[fast.DECK_LEFT]],
            *s[fast.PILE : fast.PILE + s[fast.PILE_SIZE]],
        ]
        assert np.bincount(np.array(cards) + 2).tolist() == fast.COUNTS.tolist()
        up = s[fast.STATUS : fast.STATUS + 24] == fast.UP
        for p in range(2):
            for c in range(4):
                shown = [
                    int(s[fast.VAL + 12 * p + c + 4 * r])
                    for r in range(3)
                    if up[12 * p + c + 4 * r]
                ]
                assert not (len(shown) == 3 and len(set(shown)) == 1)  # would have been cleared
                if len(shown) >= 2 and len(set(shown)) < len(shown):
                    pairs |= {v for v in shown if shown.count(v) > 1}
    assert pairs == set(range(-2, 13))
