import json
import sys
from pathlib import Path

import pytest
import torch

from table_peak.training import quoridor_az


def _run(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    small = [
        "--size",
        "5",
        "--walls",
        "4",
        "--games",
        "16",
        "--sims",
        "4",
        "--fresh",
        "100",
        "--warm-up",
        "100",
        "--batch",
        "32",
    ]
    monkeypatch.setattr(sys, "argv", ["quoridor_az", "--device", "cpu", *small, *args])
    monkeypatch.setattr("os.nice", lambda _: 0)
    quoridor_az.main()


def test_trains_resumes_and_learns_from_a_teacher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    _run(monkeypatch, "--run", str(first), "--width", "8", "--blocks", "1", "--hours", "0.001")
    rows = (first / "log.jsonl").read_text().splitlines()
    done = json.loads(rows[-1])["iteration"]
    _run(monkeypatch, "--run", str(first), "--width", "8", "--blocks", "1", "--hours", "0.003")
    rows = (first / "log.jsonl").read_text().splitlines()
    assert json.loads(rows[done])["iteration"] == done + 1

    teacher = str(first / "last.pt")
    _run(
        monkeypatch, "--run", str(second), "--width", "12", "--blocks", "2", "--hours", "0.002",
        "--teacher", teacher, "--keep-every", "1",
    )  # fmt: skip
    net = quoridor_az.load(second / "iteration_00001.pt")
    assert net.config["width"] == 12
    logits, values = net(torch.zeros(3, 8, 5, 5))
    assert logits.shape == (3, 57)
    assert values.shape == (3,)


def test_stops_at_the_given_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(monkeypatch, "--run", str(tmp_path), "--hours", "1", "--until", "2020-01-01T20:00")
    assert not (tmp_path / "log.jsonl").exists()
