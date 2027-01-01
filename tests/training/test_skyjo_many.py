"""Skyjo with three to eight players: what the agent sees, and how it is rewarded."""

import argparse
from pathlib import Path

import numpy as np
import torch

from table_peak.agents.skyjo_bots import (
    GREEDY,
    HEURISTIC,
    POCKET,
    POCKET_MANY,
    RANDOM,
    bot_action,
    table,
)
from table_peak.analysis.skyjo_habits import _choose
from table_peak.games.skyjo import fast
from table_peak.training import skyjo_env as env
from table_peak.training import skyjo_many as many
from table_peak.training.skyjo_ppo import ColumnNet


def _middle(players: int, games: int = 400, turns: int = 30):
    """Positions in the middle of rounds, both before and after a draw."""
    states, rngs = fast.new_games(np.arange(games), players)
    stop = np.random.default_rng(0).integers(0, turns, games)
    for t in range(turns):
        for i in np.flatnonzero((stop > t) & (states[:, fast.PHASE] != fast.ROUND_OVER)):
            fast.step(states[i], bot_action(states[i], HEURISTIC, rngs[i]), rngs[i])
    keep = states[:, fast.PHASE] != fast.ROUND_OVER
    return states[keep], rngs[keep]


@torch.no_grad()
def test_with_two_players_it_starts_as_the_two_player_agent() -> None:
    torch.manual_seed(0)
    old = ColumnNet(32, 2, 16, gifts=True)
    for weight in (old.move[-1].weight, old.paired.weight, old.price.weight, old.price_of.weight):
        torch.nn.init.normal_(weight)
    new = many.ManyNet(32, 2, 16)
    assert not new.load_state_dict(old.state_dict(), strict=False).unexpected_keys
    states, rngs = _middle(2)
    every = np.ones(len(states), dtype=np.bool_)
    env.plant_pairs(states, rngs, every, ~every, 0.5)
    masks, before, orders = _choose(old, states)
    now, after, places = many.choose(new, states)
    assert (masks == now).all() and (orders == places).all()
    assert np.allclose(before, after, atol=1e-4)


@torch.no_grad()
def test_it_sees_everyone_but_no_hidden_card() -> None:
    torch.manual_seed(0)
    net = many.ManyNet(32, 1, 16)
    torch.nn.init.normal_(net.others.weight)
    states, _ = _middle(5)
    size = (len(states), many.MANY_SIZE)
    obs, changed = np.zeros(size, dtype=np.float32), np.zeros(size, dtype=np.float32)
    masks = np.zeros((len(states), 25), dtype=np.bool_)
    orders = np.zeros((len(states), 12), dtype=np.int64)
    many.encode_batch(states, obs, masks, orders)
    swapped = states.copy()
    for s in swapped:  # exchange a face-down card with the next one in the deck
        hidden = np.flatnonzero(s[fast.STATUS : fast.STATUS + 60] == fast.HIDDEN)
        a, b = fast.VAL + hidden[0], fast.DECK + s[fast.DECK_LEFT] - 1
        s[a], s[b] = s[b], s[a]
    many.encode_batch(swapped, changed, masks, orders)
    assert np.allclose(obs, changed)
    other = states.copy()  # the player three seats on has a far better total
    at = np.arange(len(other)), fast.TOTAL + (other[:, fast.CURRENT] + 3) % 5
    other[at] -= 20
    many.encode_batch(other, changed, masks, orders)
    every = torch.ones(len(states), 25, dtype=torch.bool)
    a, b = (net(torch.from_numpy(x), every)[0] for x in (obs, changed))
    assert ((a - b).abs().max(1).values > 1e-5).all()


def test_chances_of_winning_are_fair_and_exact_at_the_end() -> None:
    heat = many.bot_heat(games=400)
    s = fast.new_games([0], 4)[0][0]
    out = np.zeros(fast.MAX_PLAYERS)
    many.chances(s, np.array([30, 30, 30, 30]), heat, out)
    assert np.allclose(out[:4], 0.25)
    many.chances(s, np.array([10, 30, 50, 90]), heat, out)
    assert abs(out.sum() - 1) < 1e-9 and (np.diff(out[:4]) < 0).all()
    many.chances(s, np.array([20, 20, 50, 101]), heat, out)
    assert out[:4].tolist() == [0.5, 0.5, 0, 0]


def test_everyone_learns_from_their_own_decisions() -> None:
    """Checked against the definition, one player and one decision at a time."""
    pick = np.random.default_rng(0)
    length, n, lam = 40, 6, 0.9
    values = pick.normal(size=(length, n)).astype(np.float32)
    players = pick.integers(0, 3, size=(length, n))
    dones = pick.random((length, n)) < 0.1
    rewards = pick.normal(size=(length, n, 8)).astype(np.float32) * dones[:, :, None]
    gain, good = many.advantages(values, players, rewards, dones, lam)
    for i in range(n):
        for t in range(length):
            p, total, scale, now, judged = players[t, i], 0.0, 1.0, t, False
            while True:  # follow this player's decisions to the end of the round
                later = now if dones[now, i] else now + 1
                while later < length and not dones[later, i] and players[later, i] != p:
                    later += 1
                # a round may end on this player's own next decision: that decision comes first
                if later < length and later != now and players[later, i] == p:
                    total += scale * (values[later, i] - values[now, i])
                    scale, now, judged = scale * lam, later, True
                    continue
                if later < length:
                    total += scale * (rewards[later, i, p] - values[now, i])
                    judged = True
                break
            assert good[t, i] == judged
            if judged:
                assert abs(gain[t, i] - total) < 1e-4


def test_matches_are_fair_at_every_table_size() -> None:
    for n in (2, 3, 5, 8):
        assert np.allclose(table(POCKET, POCKET, 20, n), 1)
        assert table(GREEDY, RANDOM, 30, n).mean() > 0.8 * n
    net = many.ManyNet(16, 1, 8)
    assert np.allclose(many.table_match(net, net, 4, 10), 1)


def test_larger_tables_need_other_numbers_in_the_rules() -> None:
    assert table(POCKET_MANY, POCKET, 1500, 4).mean() > 1.2
    assert table(POCKET, POCKET_MANY, 1500, 4).mean() < 0.9


def test_training_runs_and_resumes(tmp_path: Path) -> None:
    args = argparse.Namespace(
        run=str(tmp_path), start="", sizes=[3, 5], seed=0, width=16, depth=1, envs=32, steps=40,
        batch=256, epochs=1, lr=1e-3, lam=0.95, entropy=0.01, entropy_end=0.002, plant=0.5,
        anneal=1e6, eval_every=1000, eval_pairs=12, keep_every=1000, hours=0.001,
    )  # fmt: skip
    first = many.ManyTrainer(args)
    before = first.net.state_dict()["value.weight"].clone()
    assert np.isfinite(list(first.update(first.collect(), 0.01).values())).all()
    assert not torch.equal(before, first.net.state_dict()["value.weight"])
    first.iteration = 1
    first.save()
    second = many.ManyTrainer(args)
    assert (second.iteration, second.decisions) == (1, 32 * 40)
    assert torch.equal(*(x.net.state_dict()["others.weight"] for x in (first, second)))
    assert set(second.evaluate()) == {"vs_heuristic"}
