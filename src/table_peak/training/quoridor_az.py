"""AlphaZero-style self-play training for Quoridor, on any board size.

    python -m table_peak.training.quoridor_az --run runs/quoridor/5x5 --size 5 --walls 3 --hours 1

Stops cleanly after the current iteration on Ctrl-C, on SIGTERM, or when a file named STOP appears
in the run folder. Starting it again with the same --run resumes from the last checkpoint; --hours
counts training time over all starts. On 5x5 progress is
measured against perfect play (see ``quoridor_exam``).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from table_peak.agents import quoridor_search as qs
from table_peak.games.quoridor import fast
from table_peak.games.quoridor.solver import solve
from table_peak.training.quoridor_exam import Player, conversion, legal_actions, make_exam


class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.a = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.b = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.norm_a = nn.BatchNorm2d(width)
        self.norm_b = nn.BatchNorm2d(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm_a(self.a(x)))
        return F.relu(x + self.norm_b(self.b(h)))


class QuoridorNet(nn.Module):
    def __init__(self, size: int, walls: int, width: int = 64, blocks: int = 5):
        super().__init__()
        self.config = {"size": size, "walls": walls, "width": width, "blocks": blocks}
        self.stem = nn.Conv2d(qs.PLANES, width, 3, padding=1)
        self.body = nn.Sequential(*[Block(width) for _ in range(blocks)])
        self.policy = nn.Conv2d(width, 8, 1)
        self.policy_out = nn.Linear(8 * size * size, qs.num_actions(size))
        self.value = nn.Conv2d(width, 4, 1)
        self.value_out = nn.Sequential(nn.Linear(4 * size * size, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(F.relu(self.stem(planes)))
        policy = self.policy_out(F.relu(self.policy(h)).flatten(1))
        return policy, torch.tanh(self.value_out(F.relu(self.value(h)).flatten(1)).squeeze(1))


def evaluator(net: QuoridorNet, device: str) -> qs.Evaluator:
    net.eval()

    @torch.inference_mode()
    def run(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(planes).to(device, memory_format=torch.channels_last)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "mps"):
            policy, value = net(x)
        return policy.float().cpu().numpy(), value.float().cpu().numpy()

    return run


def net_player(net: QuoridorNet, device: str, sims: int, max_plies: int) -> Player:
    run = qs.cached(evaluator(net, device))

    def play(states: np.ndarray) -> np.ndarray:
        moves, _, _ = qs.search(states, run, sims, max_plies)
        return moves

    return play


class Games:
    """Self-play games in progress. Finished games become training samples."""

    def __init__(self, args: argparse.Namespace, rng: np.random.Generator):
        self.args = args
        self.rng = rng
        self.states = np.stack([self._opening() for _ in range(args.games)])
        self.history: list[list[tuple[np.ndarray, np.ndarray, int]]] = [
            [] for _ in range(args.games)
        ]
        self.turn = qs.turn_actions(args.size)

    def _opening(self) -> np.ndarray:
        """The start, or for half the games a few random moves, so that games differ."""
        while True:
            s: np.ndarray = fast.new_games(1, self.args.size, self.args.walls)[0]
            if self.rng.random() < 0.5:
                for _ in range(int(self.rng.integers(1, self.args.random_plies + 1))):
                    if s[fast.WINNER] < 0:
                        fast.apply(s, self.rng.choice(legal_actions(s)))
            if s[fast.WINNER] < 0:
                return s

    def advance(self, run: qs.Evaluator) -> tuple[list[tuple[Any, ...]], list[int]]:
        """Play one move in every game. Returns new samples and finished games' results."""
        moves, policy, _ = qs.search(
            self.states, run, self.args.sims, self.args.max_plies, self.rng, self.args.considered
        )
        samples: list[tuple[Any, ...]] = []
        results = []
        planes = np.empty((qs.PLANES, self.args.size, self.args.size), dtype=np.float32)
        for g, s in enumerate(self.states):
            qs.encode(s, planes)
            me = int(s[fast.CURRENT])
            target = policy[g][self.turn] if me else policy[g]
            self.history[g].append((planes.astype(np.float16), target.astype(np.float16), me))
            fast.apply(s, moves[g])
            winner = int(s[fast.WINNER])
            if winner >= 0 or s[fast.PLY] >= self.args.max_plies:
                results.append(winner)
                if winner < 0:
                    winner = int(fast.leader(s))
                for seen, target, player in self.history[g]:
                    z = 1.0 if winner == player else -1.0
                    samples.append((seen, target, z))
                self.history[g] = []
                self.states[g] = self._opening()
        return samples, results


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train(args: argparse.Namespace) -> None:
    os.nice(10)  # leave the machine responsive for whoever uses it
    folder = Path(args.run)
    folder.mkdir(parents=True, exist_ok=True)
    device = args.device
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    net = QuoridorNet(args.size, args.walls, args.width, args.blocks)
    net = net.to(device, memory_format=torch.channels_last)  # type: ignore[call-overload]
    # Self-play and evaluation use a running average of the weights, which is steadier.
    average = QuoridorNet(args.size, args.walls, args.width, args.blocks)
    average = average.to(device, memory_format=torch.channels_last)  # type: ignore[call-overload]
    if args.init:
        # Convolutions do not depend on the board size; the output layers start afresh.
        old = torch.load(args.init, map_location=device, weights_only=True)["average"]
        fresh_weights = net.state_dict()
        fits = {k: v for k, v in old.items() if v.shape == fresh_weights[k].shape}
        net.load_state_dict({**fresh_weights, **fits})
        print(f"kept {len(fits)} of {len(old)} tensors from {args.init}", flush=True)
    average.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    step = iteration = positions = 0
    elapsed = 0.0
    last = folder / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=True)
        net.load_state_dict(saved["net"])
        average.load_state_dict(saved["average"])
        opt.load_state_dict(saved["opt"])
        step, iteration = saved["step"], saved["iteration"]
        positions, elapsed = saved["positions"], saved["elapsed"]

    teacher = load(args.teacher, device) if args.teacher else None
    solution = solve(args.size, args.walls) if args.size <= 5 and args.walls <= 3 else None
    exam = make_exam(solution, 2000) if solution else None
    if exam:
        print(f"exam: random play errs {1 - exam.guess:.1%}", flush=True)

    games = Games(args, rng)
    replay: deque[tuple[Any, ...]] = deque(maxlen=args.buffer)
    mirror = qs.mirror_actions(args.size)
    budget = args.hours * 3600
    # Unlike time.time(), this clock pauses while the computer sleeps.
    begin = time.monotonic() - elapsed
    stop = folder / "STOP"
    stop.unlink(missing_ok=True)
    asked_to_stop: list[int] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, _: asked_to_stop.append(number))
    while True:
        elapsed = time.monotonic() - begin
        progress = elapsed / budget
        late = args.until is not None and datetime.now() >= args.until
        if progress >= 1 or late or asked_to_stop or stop.exists():
            break
        iteration += 1
        # A new network can first learn from the games of an older one, of any width.
        guide = teacher if teacher and iteration <= args.teacher_iterations else average
        run = qs.cached(evaluator(guide, device))
        results: list[int] = []
        fresh = 0
        # The replay buffer is not saved, so refill part of it after a restart.
        while fresh < args.fresh or len(replay) < args.warm_up:
            samples, ended = games.advance(run)
            replay.extend(samples)
            results += ended
            fresh += len(samples)
        positions += fresh

        lr = args.lr * min(1.0, step / 500 + 0.01) * (1.0 if progress < 0.6 else 0.1)
        for group in opt.param_groups:
            group["lr"] = lr
        net.train()
        losses = np.zeros(2)
        steps = max(1, min(fresh, args.fresh) * args.reuse // args.batch)
        for _ in range(steps):
            picked = [replay[i] for i in rng.integers(0, len(replay), args.batch)]
            planes = np.stack([p[0] for p in picked]).astype(np.float32)
            target = np.stack([p[1] for p in picked]).astype(np.float32)
            half = args.batch // 2
            planes[:half] = qs.mirror_planes(planes[:half])
            target[:half] = target[:half][:, mirror]
            x = torch.from_numpy(planes).to(device, memory_format=torch.channels_last)
            y = torch.from_numpy(target).to(device)
            z = torch.tensor([p[2] for p in picked], dtype=torch.float32, device=device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "mps"):
                policy, value = net(x)
            policy_loss = -(y * F.log_softmax(policy.float(), 1)).sum(1).mean()
            value_loss = F.mse_loss(value.float(), z)
            opt.zero_grad()
            (policy_loss + value_loss).backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            step += 1
            with torch.no_grad():
                keep = min(0.998, step / (step + 10))
                for old, new in zip(
                    average.state_dict().values(), net.state_dict().values(), strict=True
                ):
                    if old.is_floating_point():
                        old.lerp_(new, 1 - keep)
                    else:
                        old.copy_(new)
            losses += policy_loss.item(), value_loss.item()

        row: dict[str, float] = {
            "iteration": iteration,
            "minutes": round((time.monotonic() - begin) / 60, 2),
            "positions": positions,
            "policy_loss": round(losses[0] / steps, 4),
            "value_loss": round(losses[1] / steps, 4),
            "plies": round(fresh / max(1, len(results)), 1),
            "first_wins": round(float(np.mean(np.array(results) == 0)), 3),
            "cut_short": round(float(np.mean(np.array(results) < 0)), 3),
        }
        if exam and solution and iteration % args.eval_every == 0:
            for sims in (0, args.sims):
                player = net_player(average, device, sims, args.max_plies)
                row[f"mistakes_{sims}"] = round(exam.mistakes(player(exam.states)), 4)
            player = net_player(average, device, args.sims, args.max_plies)
            row["conversion"] = conversion(player, solution, 200, args.max_plies, seed=1)
        print(json.dumps(row), flush=True)
        with (folder / "log.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        state = {
            "config": net.config, "net": net.state_dict(), "average": average.state_dict(),
            "opt": opt.state_dict(), "step": step, "iteration": iteration,
            "positions": positions, "elapsed": time.monotonic() - begin,
        }  # fmt: skip
        torch.save(state, folder / "tmp.pt")
        os.replace(folder / "tmp.pt", last)
        if iteration % args.keep_every == 0:
            light = {"config": net.config, "average": average.state_dict()}
            torch.save(light, folder / f"iteration_{iteration:05d}.pt")


def load(path: str | Path, device: str = "cpu") -> QuoridorNet:
    saved = torch.load(path, map_location=device, weights_only=True)
    net = QuoridorNet(**saved["config"])
    net.load_state_dict(saved["average"])
    return net.to(device, memory_format=torch.channels_last).eval()  # type: ignore[call-overload,no-any-return]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--init", default="", help="checkpoint to start from, of any board size")
    p.add_argument("--teacher", default="", help="checkpoint that plays the first games")
    p.add_argument("--teacher-iterations", type=int, default=40)
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--until", type=datetime.fromisoformat, help="local date and time to stop at")
    p.add_argument("--device", default=pick_device())
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=5)
    p.add_argument("--walls", type=int, default=3)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--games", type=int, default=512)
    p.add_argument("--sims", type=int, default=32)
    p.add_argument("--considered", type=int, default=16)
    p.add_argument(
        "--max-plies", type=int, default=100, help="longer games go to the player nearer the goal"
    )
    p.add_argument("--random-plies", type=int, default=6)
    p.add_argument("--fresh", type=int, default=10000, help="new positions per iteration")
    p.add_argument("--warm-up", type=int, default=50_000, help="positions before training starts")
    p.add_argument("--keep-every", type=int, default=50, help="iterations between kept copies")
    p.add_argument("--reuse", type=int, default=6, help="times each position is trained on")
    p.add_argument("--buffer", type=int, default=300_000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=5)
    train(p.parse_args())


if __name__ == "__main__":
    main()
