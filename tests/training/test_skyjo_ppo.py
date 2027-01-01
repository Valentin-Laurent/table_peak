"""The Skyjo trainer runs, saves, resumes and stops when told to."""

import argparse
from pathlib import Path

import numpy as np
import torch

from table_peak.agents.skyjo_bots import RANDOM
from table_peak.analysis.skyjo_habits import FIELD, LOOK, _choose, _look_all
from table_peak.games.skyjo.fast import new_games
from table_peak.training import skyjo_env as env
from table_peak.training.skyjo_ppo import (
    ColumnNet,
    SkyjoNet,
    Trainer,
    add_gifts,
    build,
    head_to_head,
    match,
)


def _args(run: Path) -> argparse.Namespace:
    return argparse.Namespace(
        run=str(run), hours=1.0, net="columns", device="cpu", seed=0, plant=0.25,
        width=32, depth=1, envs=64, steps=16,
        batch=256, epochs=1, lr=1e-3, lam=0.95, entropy=0.03, entropy_end=0.002, anneal=1e6,
        eval_every=1000, eval_pairs=4, keep_every=1000,
    )  # fmt: skip


def test_resume_continues_from_the_checkpoint(tmp_path: Path) -> None:
    first = Trainer(_args(tmp_path))
    before = first.net.value.weight.clone()
    stats = first.update(first.collect(), 0.01)
    first.iteration += 1
    first.save()
    assert np.isfinite(list(stats.values())).all()
    assert not torch.equal(before, first.net.value.weight)

    second = Trainer(_args(tmp_path))
    assert (second.iteration, second.decisions) == (1, 64 * 16)
    assert torch.equal(first.net.value.weight, second.net.value.weight)


def test_advantages_flip_sign_between_players(tmp_path: Path) -> None:
    """With a critic that knows nothing, a round's last move earns exactly its reward."""
    trainer = Trainer(_args(tmp_path))
    torch.nn.init.zeros_(trainer.net.value.weight)
    torch.nn.init.zeros_(trainer.net.value.bias)
    trainer.args.steps, trainer.args.lam = 200, 1.0
    data = trainer.collect()
    returns = data["returns"].reshape(200, -1)
    sizes = returns.abs()
    # Undiscounted and zero-sum: along a round only the sign may change from move to move.
    same = torch.isclose(sizes[1:], sizes[:-1], atol=1e-5).float().mean()
    assert same > 0.9
    assert (returns[1:] * returns[:-1] < 0).any()


def test_match_scores_each_deal_from_both_seats() -> None:
    points = match(SkyjoNet(16, 1), RANDOM, 5)
    assert points.shape == (5,)
    assert ((points >= 0) & (points <= 1)).all()


def test_column_net_treats_columns_alike() -> None:
    """Reordering our columns must reorder the move logits and change nothing else."""
    states, _ = new_games(np.arange(8))
    obs = np.zeros((8, env.OBS_SIZE), dtype=np.float32)
    masks = np.zeros((8, 25), dtype=np.bool_)
    env.encode_batch(states, obs, masks, np.zeros((8, 12), dtype=np.int64))
    net = ColumnNet(32, 1, 16)
    torch.nn.init.normal_(net.move[-1].weight)
    torch.nn.init.normal_(net.paired.weight)
    order = [2, 0, 3, 1]
    size = 3 * env.SLOT_KINDS
    moved = obs.copy()
    moved[:, : 4 * size] = obs[:, : 4 * size].reshape(8, 4, size)[:, order].reshape(8, -1)
    every = torch.ones(8, 25, dtype=torch.bool)
    a, va = net(torch.from_numpy(obs), every)
    b, vb = net(torch.from_numpy(moved), every)
    assert torch.allclose(va, vb, atol=1e-5)
    assert torch.allclose(a[:, 0], b[:, 0], atol=1e-5)
    for start in (1, 13):
        x = a[:, start : start + 12].reshape(8, 4, 3)[:, order]
        assert torch.allclose(x, b[:, start : start + 12].reshape(8, 4, 3), atol=1e-5)


@torch.no_grad()
def test_gifts_start_free_and_are_priced_on_the_right_moves(tmp_path) -> None:
    """A price on gifts must touch exactly the moves that leave a card the opponent needs."""
    old = ColumnNet(32, 1, 16)
    opt = torch.optim.Adam(old.parameters())
    saved = {"config": old.config, "net": old.state_dict(), "opt": opt.state_dict()}
    add_gifts(saved)
    net = build(saved["config"])
    net.load_state_dict(saved["net"])
    torch.optim.Adam(net.parameters()).load_state_dict(saved["opt"])

    states, rngs = new_games(np.arange(20_000))
    every = np.ones(len(states), dtype=np.bool_)
    env.plant_pairs(states, rngs, every, ~every, 1.0)
    masks, before, orders = _choose(old, states)
    assert np.allclose(before, _choose(net, states)[1])
    assert isinstance(net, ColumnNet)
    torch.nn.init.constant_(net.price.bias, -5.0)
    after = _choose(net, states)[1]
    found = 0
    for a in range(1, 25):
        rows = np.flatnonzero(masks[:, a])
        x = np.empty((len(rows), len(LOOK)), dtype=np.int64)
        _look_all(states[rows], np.full(len(rows), a), orders[rows], x)
        gives = x[:, FIELD["gives"]] == 1
        assert np.allclose(after[rows, a] - before[rows, a], np.where(gives, -5.0, 0.0), atol=1e-4)
        found += int(gives.sum())
    assert found > 500


def test_head_to_head_is_even_for_equal_agents() -> None:
    net = SkyjoNet(16, 1)
    assert (head_to_head(net, net, 20) == 0.5).all()
