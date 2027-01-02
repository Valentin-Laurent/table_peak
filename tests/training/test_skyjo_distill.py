"""Teaching a policy from its lookahead."""

import sys

import numpy as np
import pytest
import torch

from table_peak.games.skyjo.fast import new_games
from table_peak.training import skyjo_distill
from table_peak.training import skyjo_env as env
from table_peak.training.skyjo_ppo import ColumnNet, load


def test_teaching_changes_the_policy_and_keeps_the_value_and_progress(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(0)
    net = ColumnNet(width=16, depth=1, token=8)
    table = np.full((env.SIZE, env.SIZE, 2), 0.5)
    saved = {"config": net.config, "net": net.state_dict(), "table": table, "iteration": 7}
    torch.save(saved, tmp_path / "agent.pt")
    monkeypatch.setattr(skyjo_distill, "match", lambda *a, **k: np.zeros(2))
    argv = ["x", "--agent", str(tmp_path / "agent.pt"), "--out", str(tmp_path / "taught.pt")]
    argv += ["--plant", "0.5", "--keep", "0", "--blatant", "0.01", "--hours", "0.0015", "--gifts"]
    monkeypatch.setattr(sys, "argv", argv)
    skyjo_distill.main()

    taught, _ = load(tmp_path / "taught.pt")
    assert torch.load(tmp_path / "taught.pt", weights_only=False)["iteration"] == 7
    states, _ = new_games(np.arange(200))
    obs = np.zeros((200, env.OBS_SIZE), dtype=np.float32)
    masks = np.zeros((200, 25), dtype=np.bool_)
    env.encode_batch(states, obs, masks, np.zeros((200, 12), dtype=np.int64))
    with torch.no_grad():
        o, m = torch.from_numpy(obs), torch.from_numpy(masks)
        before, after = net(o, m), taught(o, m)
    legal = m
    assert (before[0] - after[0])[legal].abs().max() > 0.01
    assert (before[1] - after[1]).abs().max() < 0.2
