"""Self-play PPO for two-player Skyjo.

    python -m table_peak.training.skyjo_ppo --run runs/skyjo/first --hours 8

Stops cleanly on Ctrl-C, on SIGTERM, at the deadline, or when a file named STOP appears in the
run folder. Starting it again with the same --run resumes from the last checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from table_peak.agents.skyjo_bots import GREEDY, HEURISTIC, rate
from table_peak.agents.skyjo_lookahead import Lookahead
from table_peak.games.skyjo.fast import CURRENT, NUM_ACTIONS, SLOTS, TOTAL, new_games
from table_peak.training import skyjo_env as env

REWARD_SCALE = 6.0  # win-chance changes are small; this brings returns near unit size


class SkyjoNet(nn.Module):
    """Policy logits and value (scaled change in win chance, for the player to move)."""

    def __init__(self, width: int = 512, depth: int = 3):
        super().__init__()
        self.config = {"width": width, "depth": depth}
        layers: list[nn.Module] = []
        size = env.OBS_SIZE
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.LayerNorm(width), nn.ReLU()]
            size = width
        self.body = nn.Sequential(*layers)
        self.policy = nn.Linear(width, NUM_ACTIONS)
        self.value = nn.Linear(width, 1)
        nn.init.orthogonal_(self.policy.weight, 0.01)
        nn.init.zeros_(self.policy.bias)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        return self.policy(h).masked_fill(~mask, -1e9), self.value(h).squeeze(-1)


def load(path: str | Path, device: str = "cpu") -> tuple[SkyjoNet, np.ndarray]:
    """The network of a checkpoint and its win table."""
    saved = torch.load(path, map_location=device, weights_only=False)
    net = SkyjoNet(**saved["config"]).to(device)
    net.load_state_dict(saved["net"])
    return net, saved["table"]


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def match(
    net: SkyjoNet,
    bot: np.ndarray,
    pairs: int,
    seed: int = 1_000_000_000,
    lookahead: Lookahead | None = None,
) -> np.ndarray:
    """Whole games against a bot, each deal played from both seats. Net's points, per pair."""
    device = next(net.parameters()).device
    n = 2 * pairs
    states, rngs = new_games(seed + np.arange(n) // 2)
    seats = np.arange(n) % 2
    live = np.ones(n, dtype=np.bool_)
    while True:
        env.advance(states, rngs, bot, seats, live)
        rows = np.flatnonzero(live)
        if len(rows) == 0:
            break
        obs = np.zeros((len(rows), env.OBS_SIZE), dtype=np.float32)
        masks = np.zeros((len(rows), NUM_ACTIONS), dtype=np.bool_)
        orders = np.zeros((len(rows), SLOTS), dtype=np.int64)
        env.encode_batch(states[rows], obs, masks, orders)
        if lookahead is not None:
            actions = lookahead.actions(states[rows], rngs[rows])
        else:
            logits, _ = net(torch.from_numpy(obs).to(device), torch.from_numpy(masks).to(device))
            actions = logits.argmax(-1).cpu().numpy()
        env.act(states, rngs, rows, actions, orders)
    mine = states[np.arange(n), TOTAL + seats]
    other = states[np.arange(n), TOTAL + 1 - seats]
    points = np.where(mine < other, 1.0, np.where(mine == other, 0.5, 0.0))
    return points.reshape(-1, 2).mean(1)


class Trainer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.run = Path(args.run)
        self.run.mkdir(parents=True, exist_ok=True)
        self.device = args.device or pick_device()
        self.net = SkyjoNet(args.width, args.depth).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, eps=1e-5)
        self.iteration, self.decisions = 0, 0
        self.results: deque[np.ndarray] = deque(maxlen=20)
        if self.checkpoint.exists():
            saved = torch.load(self.checkpoint, map_location=self.device, weights_only=False)
            self.net.load_state_dict(saved["net"])
            self.opt.load_state_dict(saved["opt"])
            self.iteration, self.decisions = saved["iteration"], saved["decisions"]
            self.table = saved["table"]
            print(f"resumed at iteration {self.iteration}", flush=True)
        else:
            states, rngs = new_games(np.arange(50_000))
            results = np.zeros((len(states), 3), dtype=np.int64)
            env.bot_rounds(states, rngs, HEURISTIC, results)
            self.table = env.win_table(results)
        seeds = np.random.default_rng([args.seed, self.iteration]).integers(1 << 62, size=args.envs)
        self.states, self.rngs = new_games(seeds)

    @property
    def checkpoint(self) -> Path:
        return self.run / "last.pt"

    def save(self, name: str = "last.pt") -> None:
        saved = {
            "config": self.net.config,
            "net": self.net.state_dict(),
            "opt": self.opt.state_dict(),
            "iteration": self.iteration,
            "decisions": self.decisions,
            "table": self.table,
        }
        partial = self.run / f"{name}.partial"
        torch.save(saved, partial)
        os.replace(partial, self.run / name)

    @torch.no_grad()
    def collect(self) -> dict[str, torch.Tensor]:
        n, length = self.args.envs, self.args.steps
        obs = np.zeros((length, n, env.OBS_SIZE), dtype=np.float32)
        masks = np.zeros((length, n, NUM_ACTIONS), dtype=np.bool_)
        orders = np.zeros((n, SLOTS), dtype=np.int64)
        actions = np.zeros((length, n), dtype=np.int64)
        logps = np.zeros((length, n), dtype=np.float32)
        values = np.zeros((length + 1, n), dtype=np.float32)
        players = np.zeros((length + 1, n), dtype=np.int64)
        rewards = np.zeros((length, n), dtype=np.float32)
        dones = np.zeros((length, n), dtype=np.bool_)
        results = np.zeros((n, 3), dtype=np.int64)
        for t in range(length):
            env.encode_batch(self.states, obs[t], masks[t], orders)
            players[t] = self.states[:, CURRENT]
            logits, value = self.net(
                torch.from_numpy(obs[t]).to(self.device), torch.from_numpy(masks[t]).to(self.device)
            )
            logp = torch.log_softmax(logits, -1)
            action = torch.multinomial(logp.exp(), 1)
            actions[t] = action.squeeze(1).cpu().numpy()
            logps[t] = logp.gather(1, action).squeeze(1).cpu().numpy()
            values[t] = value.cpu().numpy()
            env.step_batch(
                self.states,
                self.rngs,
                actions[t],
                orders,
                self.table,
                rewards[t],
                dones[t],
                results,
            )
            self.results.append(results[dones[t]].copy())
        last_obs, last_masks = np.zeros_like(obs[0]), np.zeros_like(masks[0])
        env.encode_batch(self.states, last_obs, last_masks, orders)
        players[length] = self.states[:, CURRENT]
        values[length] = (
            self.net(
                torch.from_numpy(last_obs).to(self.device),
                torch.from_numpy(last_masks).to(self.device),
            )[1]
            .cpu()
            .numpy()
        )
        # The game is zero-sum: what comes next is worth the opposite to the other player.
        advantages = np.zeros((length, n), dtype=np.float32)
        ahead = np.zeros(n, dtype=np.float32)
        for t in reversed(range(length)):
            sign = np.where(players[t + 1] == players[t], 1.0, -1.0) * ~dones[t]
            delta = REWARD_SCALE * rewards[t] + sign * values[t + 1] - values[t]
            ahead = delta + self.args.lam * sign * ahead
            advantages[t] = ahead
        returns = advantages + values[:-1]
        self.decisions += n * length
        flat = {
            "obs": obs,
            "masks": masks,
            "actions": actions,
            "logps": logps,
            "advantages": advantages,
            "returns": returns,
        }
        return {
            k: torch.from_numpy(v.reshape(n * length, *v.shape[2:])).to(self.device)
            for k, v in flat.items()
        }

    def update(self, data: dict[str, torch.Tensor], entropy_weight: float) -> dict[str, float]:
        size = len(data["actions"])
        stats = []
        for _ in range(self.args.epochs):
            order = torch.randperm(size, device=self.device)
            for start in range(0, size, self.args.batch):
                rows = order[start : start + self.args.batch]
                batch = {k: v[rows] for k, v in data.items()}
                logits, value = self.net(batch["obs"], batch["masks"])
                logp = torch.log_softmax(logits, -1)
                entropy = -(logp.exp() * logp.clamp(min=-50)).sum(-1).mean()
                ratio = (logp.gather(1, batch["actions"][:, None])[:, 0] - batch["logps"]).exp()
                adv = batch["advantages"]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                error = ((value - batch["returns"]) ** 2).mean()
                loss = -gain + 0.5 * error - entropy_weight * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                stats.append(torch.stack([entropy, error, (ratio - 1).abs().mean()]).detach())
        entropy, error, shift = torch.stack(stats).mean(0).tolist()
        explained = 1 - error / float(data["returns"].var())
        return {"entropy": entropy, "explained": explained, "policy_shift": shift}

    def train(self) -> None:
        args = self.args
        stop = {"now": False}
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.update(now=True))
        (self.run / "STOP").unlink(missing_ok=True)
        deadline = time.time() + 3600 * args.hours
        while not stop["now"] and time.time() < deadline and not (self.run / "STOP").exists():
            # Decisions, not hours, drive the schedule, so a resumed run continues it.
            left = max(0.0, 1 - self.decisions / args.anneal)
            for group in self.opt.param_groups:
                group["lr"] = args.lr * max(left, 0.05)
            began = time.time()
            data = self.collect()
            collected = time.time()
            stats = self.update(data, args.entropy_end + left * (args.entropy - args.entropy_end))
            self.iteration += 1
            line: dict[str, object] = {
                "iteration": self.iteration,
                "decisions": self.decisions,
                "collect_s": round(collected - began, 2),
                "update_s": round(time.time() - collected, 2),
                **{k: round(v, 4) for k, v in stats.items()},
            }
            if self.iteration % args.eval_every == 0:
                recent = np.concatenate(self.results)
                line["mean_score"] = round(float(recent[:, :2].mean()), 2)
                line["vs_greedy"] = rate(match(self.net, GREEDY, args.eval_pairs // 4))
                line["vs_heuristic"] = rate(match(self.net, HEURISTIC, args.eval_pairs))
                if len(recent) > 5000:
                    self.table = env.win_table(recent)
                self.save()
            if self.iteration % args.keep_every == 0:
                self.save(f"iter{self.iteration:06d}.pt")
            with (self.run / "log.jsonl").open("a") as log:
                log.write(json.dumps(line) + "\n")
            if "vs_heuristic" in line:
                print(line, flush=True)
        self.save()
        print(f"stopped at iteration {self.iteration}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--device", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--entropy", type=float, default=0.03)
    p.add_argument("--entropy-end", type=float, default=0.002)
    p.add_argument("--anneal", type=float, default=2e9, help="decisions over which to anneal")
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-pairs", type=int, default=1000)
    p.add_argument("--keep-every", type=int, default=200)
    Trainer(p.parse_args()).train()


if __name__ == "__main__":
    main()
