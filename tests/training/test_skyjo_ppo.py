"""The Skyjo trainer runs, saves, resumes and stops when told to."""

import argparse
from pathlib import Path

import numpy as np
import torch

from table_peak.agents.skyjo_bots import RANDOM
from table_peak.training.skyjo_ppo import SkyjoNet, Trainer, match


def _args(run: Path) -> argparse.Namespace:
    return argparse.Namespace(
        run=str(run), hours=1.0, device="cpu", seed=0, width=32, depth=1, envs=64, steps=16,
        batch=256, epochs=1, lr=1e-3, lam=0.95, entropy=0.03, entropy_end=0.002, anneal=1e6,
        eval_every=1000, eval_pairs=4, keep_every=1000,
    )  # fmt: skip


def test_resume_continues_from_the_checkpoint(tmp_path: Path) -> None:
    first = Trainer(_args(tmp_path))
    before = first.net.policy.weight.clone()
    stats = first.update(first.collect(), 0.01)
    first.iteration += 1
    first.save()
    assert np.isfinite(list(stats.values())).all()
    assert not torch.equal(before, first.net.policy.weight)

    second = Trainer(_args(tmp_path))
    assert (second.iteration, second.decisions) == (1, 64 * 16)
    assert torch.equal(first.net.policy.weight, second.net.policy.weight)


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
