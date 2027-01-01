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
from typing import Any

import numpy as np
import torch
from torch import nn

from table_peak.agents.skyjo_bots import GREEDY, HEURISTIC, rate
from table_peak.agents.skyjo_lookahead import Lookahead
from table_peak.games.skyjo.fast import (
    CURRENT,
    NUM_ACTIONS,
    NUM_VALUES,
    PHASE,
    ROUND_OVER,
    SLOTS,
    TOTAL,
    new_games,
)
from table_peak.training import skyjo_env as env

REWARD_SCALE = 6.0  # win-chance changes are small; this brings returns near unit size


class SkyjoNet(nn.Module):
    """Policy logits and value (scaled change in win chance, for the player to move)."""

    def __init__(self, width: int = 512, depth: int = 3):
        super().__init__()
        self.config: dict[str, object] = {"width": width, "depth": depth}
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


class ColumnNet(nn.Module):
    """Reads each column as a whole, together with the card in play.

    Scoring in Skyjo happens by column, and a column has under a thousand distinct contents,
    so each gets its own learned vector, as does each pairing with the card in play. Columns
    share these vectors and the move head, so what is learned for one holds for all four.

    The opponent's columns reach the move head only in summary, which hides that one of our
    cards is the very one they wait for. With ``gifts``, every move that would leave them such
    a card pays a learned price, which depends on the card and the situation.
    """

    KINDS = env.SLOT_KINDS
    CARDS = NUM_VALUES
    number: torch.Tensor
    steps: torch.Tensor
    cards: torch.Tensor
    completes: torch.Tensor
    kinds: torch.Tensor

    def __init__(self, width: int = 256, depth: int = 2, token: int = 64, gifts: bool = False):
        super().__init__()
        self.config: dict[str, object] = {
            "kind": "columns", "width": width, "depth": depth, "token": token,
        }  # fmt: skip
        self.gifts = gifts
        if gifts:
            self.config["gifts"] = True
        # Observations sort each column, so only non-increasing triples occur: 969 of them.
        k = self.KINDS
        triples = [(a, b, c) for a in range(k) for b in range(a + 1) for c in range(b + 1)]
        contents = self.contents = len(triples)
        number = torch.zeros(k**3, dtype=torch.long)
        for i, (a, b, c) in enumerate(triples):
            number[(a * k + b) * k + c] = i
        self.alone = nn.Embedding(2 * contents, token)
        self.paired = nn.Embedding(2 * contents * self.CARDS, token)
        nn.init.normal_(self.alone.weight, std=0.1)
        nn.init.zeros_(self.paired.weight)
        self.rest = env.OBS_SIZE - 2 * SLOTS * self.KINDS
        layers: list[nn.Module] = []
        size = 2 * token + self.rest
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.LayerNorm(width), nn.ReLU()]
            size = width
        self.body = nn.Sequential(*layers)
        self.value = nn.Linear(width, 1)
        self.draw = nn.Linear(width, 1)
        self.join = nn.Linear(width, token)
        self.move = nn.Sequential(nn.Linear(token, token), nn.ReLU(), nn.Linear(token, 6))
        nn.init.orthogonal_(self.move[-1].weight, 0.01)
        nn.init.zeros_(self.move[-1].bias)
        if gifts:
            self.price = nn.Linear(width, 2)  # of a card replaced, and of a card turned down
            self.price_of = nn.Embedding(self.CARDS, 2)
            for weight in (self.price.weight, self.price.bias, self.price_of.weight):
                nn.init.zeros_(weight)
            # For each column content, the kind of card that would complete it (0: none).
            pairs = [
                a if a == b >= 2 and 0 < c < a else b if b == c >= 2 and a > b else 0
                for a, b, c in triples
            ]
            self.register_buffer("completes", torch.tensor(pairs), persistent=False)
            self.register_buffer("kinds", torch.tensor(triples), persistent=False)
        steps = torch.arange(self.KINDS).float()[:, None] * torch.tensor(
            [[self.KINDS**2, self.KINDS, 1]]
        )
        self.register_buffer("number", number, persistent=False)
        self.register_buffer("steps", steps.T.reshape(-1), persistent=False)
        self.register_buffer("cards", torch.arange(self.CARDS).float(), persistent=False)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(obs)
        rest = obs[:, -self.rest :]
        content = (obs[:, : -self.rest].reshape(n, 8, 3 * self.KINDS) @ self.steps).long()
        content = self.number[content]
        content[:, 4:] += self.contents
        # The card in play is the one just drawn, or else the top of the pile.
        top, drawn = rest[:, : self.CARDS], rest[:, self.CARDS : 2 * self.CARDS]
        has_drawn = drawn.sum(1, keepdim=True)
        card = ((drawn + (1 - has_drawn) * top) @ self.cards).long()
        columns = self.alone(content) + self.paired(content * self.CARDS + card[:, None])
        summary = columns.reshape(n, 2, 4, -1).sum(2).reshape(n, -1)
        h = self.body(torch.cat([summary, rest], 1))
        moves = self.move(torch.relu(columns[:, :4] + self.join(h)[:, None]))
        # Per column: three "place" logits, then three "flip" logits.
        place, flip = moves[:, :, :3].reshape(n, 12), moves[:, :, 3:].reshape(n, 12)
        if self.gifts:
            wanted = self.completes[content[:, 4:] - self.contents]  # kinds, one per column
            mine = obs[:, : SLOTS * self.KINDS].reshape(n, SLOTS, self.KINDS).argmax(-1)
            given = (mine[:, :, None] == wanted[:, None]).any(-1) & (mine >= 2)
            price, old = self.price(h), (mine - 2).clamp(min=0)
            place = place + given * (price[:, :1] + self.price_of(old)[:, :, 0])
            turned_down = (card[:, None] + 2 == wanted).any(-1)
            flip = flip + (turned_down * (price[:, 1] + self.price_of(card)[:, 1]))[:, None]
        logits = torch.cat([self.draw(h), place, flip], 1)
        return logits.masked_fill(~mask, -1e9), self.value(h).squeeze(-1)


def build(config: dict[str, Any]) -> SkyjoNet | ColumnNet:
    options = {k: v for k, v in config.items() if k != "kind"}
    return ColumnNet(**options) if config.get("kind") == "columns" else SkyjoNet(**options)


def add_gifts(saved: dict[str, Any]) -> None:
    """Let the column network of a checkpoint see gifts. It plays as before until trained."""
    old = len(saved["net"])
    net = build({**saved["config"], "gifts": True})
    missing = net.load_state_dict(saved["net"], strict=False).missing_keys
    saved["config"], saved["net"] = net.config, net.state_dict()
    if "opt" in saved:  # the new weights come last, so the optimizer's numbering still holds
        assert list(saved["net"])[old:] == missing
        for group in saved["opt"]["param_groups"]:
            group["params"] = list(range(len(list(net.parameters()))))


def load(path: str | Path, device: str = "cpu") -> tuple[SkyjoNet | ColumnNet, np.ndarray]:
    """The network of a checkpoint and its win table."""
    saved = torch.load(path, map_location=device, weights_only=False)
    net = build(saved["config"]).to(device)
    net.load_state_dict(saved["net"])
    return net, saved["table"]


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def match(
    net: SkyjoNet | ColumnNet,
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


@torch.no_grad()
def head_to_head(
    a: SkyjoNet | ColumnNet | Lookahead,
    b: SkyjoNet | ColumnNet | Lookahead,
    pairs: int,
    seed: int = 2_000_000_000,
) -> np.ndarray:
    """Whole games between two agents, each deal played from both seats. Points of a, per pair."""
    n = 2 * pairs
    states, rngs = new_games(seed + np.arange(n) // 2)
    seats = np.arange(n) % 2
    live = np.ones(n, dtype=np.bool_)
    while True:
        env.deal_next(states, rngs, live)
        if not live.any():
            break
        for agent, mine in ((a, True), (b, False)):
            rows = np.flatnonzero(live & (states[:, PHASE] != ROUND_OVER))
            rows = rows[(states[rows, CURRENT] == seats[rows]) == mine]
            if len(rows) == 0:
                continue
            obs = np.zeros((len(rows), env.OBS_SIZE), dtype=np.float32)
            masks = np.zeros((len(rows), NUM_ACTIONS), dtype=np.bool_)
            orders = np.zeros((len(rows), SLOTS), dtype=np.int64)
            env.encode_batch(states[rows], obs, masks, orders)
            if isinstance(agent, Lookahead):
                actions = agent.actions(states[rows], rngs[rows])
            else:
                actions = (
                    agent(torch.from_numpy(obs), torch.from_numpy(masks))[0].argmax(-1).numpy()
                )
            env.act(states, rngs, rows, actions, orders)
    totals = states[np.arange(n)[:, None], TOTAL + np.stack([seats, 1 - seats], 1)]
    points = np.where(totals[:, 0] == totals[:, 1], 0.5, totals[:, 0] < totals[:, 1])
    return points.reshape(-1, 2).mean(1)


class Trainer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.set_up()
        self.device = args.device or pick_device()
        saved = None
        config: dict[str, Any] = {"kind": args.net, "width": args.width, "depth": args.depth}
        if args.net == "columns":
            config["gifts"] = True
        if self.checkpoint.exists():
            saved = torch.load(self.checkpoint, map_location=self.device, weights_only=False)
            config = saved["config"]
        self.net = build(config).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, eps=1e-5)
        self.iteration, self.decisions = 0, 0
        self.results: deque[np.ndarray] = deque(maxlen=20)
        if saved is not None:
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
        self.planted = np.zeros(args.envs, dtype=np.bool_)

    def set_up(self) -> None:
        self.run = Path(self.args.run)
        self.run.mkdir(parents=True, exist_ok=True)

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
            self.results.append(results[dones[t] & ~self.planted].copy())
            if self.args.plant > 0:
                env.plant_pairs(self.states, self.rngs, dones[t], self.planted, self.args.plant)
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

    def evaluate(self) -> dict[str, object]:
        """Measure the agent, and refresh the win table from its own recent rounds."""
        recent = np.concatenate(self.results)
        if len(recent) > 5000:
            self.table = env.win_table(recent)
        pairs = self.args.eval_pairs
        return {
            "mean_score": round(float(recent[:, :2].mean()), 2),
            "vs_greedy": rate(match(self.net, GREEDY, pairs // 4)),
            "vs_heuristic": rate(match(self.net, HEURISTIC, pairs)),
        }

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
                line |= self.evaluate()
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
    p.add_argument("--net", default="columns", choices=["columns", "slots"])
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
    p.add_argument("--plant", type=float, default=0.25, help="rounds that start with a pair")
    p.add_argument("--anneal", type=float, default=2e9, help="decisions over which to anneal")
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-pairs", type=int, default=1000)
    p.add_argument("--keep-every", type=int, default=200)
    Trainer(p.parse_args()).train()


if __name__ == "__main__":
    main()
