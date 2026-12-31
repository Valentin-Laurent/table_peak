"""One-turn lookahead: honest about hidden cards, and right where the answer is known."""

import numpy as np

from table_peak.agents.skyjo_bots import HEURISTIC, RANDOM
from table_peak.agents.skyjo_lookahead import Lookahead
from table_peak.games.skyjo import fast
from table_peak.training import skyjo_env as env
from table_peak.training.skyjo_ppo import REWARD_SCALE, SkyjoNet, match


def _lookahead(**options):
    states, rngs = fast.new_games(np.arange(3000))
    results = np.zeros((len(states), 3), dtype=np.int64)
    env.bot_rounds(states, rngs, HEURISTIC, results)
    return Lookahead(SkyjoNet(16, 1), env.win_table(results), REWARD_SCALE, **options)


def _last_turn():
    """The opponent has just ended the round; we hold two face-up 12s and see a -2."""
    states, rngs = fast.new_games([11])
    s = states[0]
    s[fast.CURRENT], s[fast.ENDER], s[fast.TURNS] = 0, 1, 1
    s[fast.STATUS : fast.STATUS + 24] = fast.UP
    s[fast.VAL : fast.VAL + 12] = [12, 3, 4, 5, 1, 2, 3, 4, 5, 6, 7, 12]
    s[fast.VAL + 12 : fast.VAL + 24] = [4, 3, 4, 5, 1, 2, 3, 4, 5, 6, 7, 4]
    s[fast.PILE + s[fast.PILE_SIZE] - 1] = -2
    return states, rngs


def test_takes_the_obvious_card_on_the_last_turn() -> None:
    states, rngs = _last_turn()
    action = _lookahead().actions(states, rngs)
    orders = np.zeros((1, 12), dtype=np.int64)
    obs = np.zeros((1, env.OBS_SIZE), dtype=np.float32)
    env.encode_batch(states, obs, np.zeros((1, 25), dtype=np.bool_), orders)
    assert env._real_action(action[0], orders[0]) in (fast.PLACE + 0, fast.PLACE + 11)


def test_values_do_not_depend_on_hidden_cards() -> None:
    look = _lookahead(keep=0.0)
    states, rngs = fast.new_games(np.arange(6))
    changed = states.copy()
    changed[:, [fast.VAL + 7, fast.DECK]] = states[:, [fast.DECK, fast.VAL + 7]]
    changed[:, [fast.VAL + 22, fast.DECK + 90]] = states[:, [fast.DECK + 90, fast.VAL + 22]]
    assert (changed != states).any()
    a, b = look.q_values(states, rngs), look.q_values(changed, rngs)
    assert np.isfinite(a[:, 0]).all()
    assert np.allclose(np.nan_to_num(a, neginf=-9), np.nan_to_num(b, neginf=-9), atol=1e-5)


def test_a_constant_critic_makes_every_choice_equal() -> None:
    """Weights must sum to one along every branch, draws included."""
    look = _lookahead(keep=0.0)
    for p in look.net.value.parameters():
        p.data.zero_()
    look.net.value.bias.data.fill_(0.7)
    q = look.q_values(*fast.new_games(np.arange(6)))
    assert np.allclose(q[np.isfinite(q)], -0.7, atol=1e-5)


def test_plays_whole_games() -> None:
    look = _lookahead()
    assert match(look.net, RANDOM, 3, lookahead=look).shape == (3,)


def test_lessons_cover_every_draw() -> None:
    states, rngs = fast.new_games(np.arange(4))
    best, obs, masks, q = _lookahead(keep=0.0).lessons(states, rngs)
    assert len(obs) == len(masks) == len(q) == 4 * 16
    assert (q[:4] == best).all()
    assert (np.isfinite(q[4:]) == masks[4:]).all()
