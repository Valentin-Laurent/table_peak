"""Train a precise value network for a fixed Skyjo player, for use with lookahead.

    python -m table_peak.training.skyjo_critic --agent last.pt --out critic.pt --hours 0.5

PPO's own critic chases a moving policy. Here the player stays fixed, and three things make the
estimate sharper: fresh data for every step, averaged weights, and a few random moves so that
the network also knows the positions lookahead asks about but the player avoids.
"""

from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import torch

from table_peak.games.skyjo.fast import CURRENT, NUM_ACTIONS, SLOTS, new_games
from table_peak.training import skyjo_env as env
from table_peak.training.skyjo_ppo import REWARD_SCALE, build, load, pick_device


class Critic:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = args.device or pick_device()
        self.player, self.table = load(args.agent, self.device)
        self.net = build({"kind": args.net, "width": args.width, "depth": args.depth}).to(
            self.device
        )
        if os.path.exists(args.out):
            self.net.load_state_dict(load(args.out, self.device)[0].state_dict())
            print("continuing from", args.out, flush=True)
        self.mean = copy.deepcopy(self.net)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr)
        seeds = np.random.default_rng(time.time_ns()).integers(1 << 62, size=args.envs)
        self.states, self.rngs = new_games(seeds)
        self.pick = np.random.default_rng(seeds[0])

    @torch.no_grad()
    def collect(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n, length = self.args.envs, self.args.steps
        obs = np.zeros((length + 1, n, env.OBS_SIZE), dtype=np.float32)
        masks = np.zeros((length + 1, n, NUM_ACTIONS), dtype=np.bool_)
        orders = np.zeros((n, SLOTS), dtype=np.int64)
        values = np.zeros((length + 1, n), dtype=np.float32)
        players = np.zeros((length + 1, n), dtype=np.int64)
        rewards = np.zeros((length, n), dtype=np.float32)
        dones = np.zeros((length, n), dtype=np.bool_)
        strayed = np.zeros((length, n), dtype=np.bool_)
        results = np.zeros((n, 3), dtype=np.int64)
        for t in range(length + 1):
            env.encode_batch(self.states, obs[t], masks[t], orders)
            players[t] = self.states[:, CURRENT]
            o = torch.from_numpy(obs[t]).to(self.device)
            m = torch.from_numpy(masks[t]).to(self.device)
            values[t] = self.mean(o, m)[1].cpu().numpy()
            if t == length:
                break
            logits = self.player(o, m)[0] / self.args.temperature
            action = torch.multinomial(logits.softmax(-1), 1).squeeze(1).cpu().numpy()
            strayed[t] = self.pick.random(n) < self.args.explore
            noise = np.where(masks[t], self.pick.random(masks[t].shape), -1.0).argmax(1)
            action = np.where(strayed[t], noise, action)
            env.step_batch(
                self.states, self.rngs, action, orders, self.table, rewards[t], dones[t], results
            )
        targets = np.zeros((length, n), dtype=np.float32)
        ahead = values[length].copy()  # estimate of the next position, from its own mover
        for t in reversed(range(length)):
            sign = np.where(players[t + 1] == players[t], 1.0, -1.0) * ~dones[t]
            targets[t] = REWARD_SCALE * rewards[t] + sign * ahead
            # After a random move the outcome says nothing about how good this position is.
            mix = np.where(strayed[t], 0.0, self.args.lam)
            ahead = mix * targets[t] + (1 - mix) * values[t]
        use = torch.from_numpy(~strayed.reshape(-1))
        return (
            torch.from_numpy(obs[:-1].reshape(-1, env.OBS_SIZE))[use].to(self.device),
            torch.from_numpy(masks[:-1].reshape(-1, NUM_ACTIONS))[use].to(self.device),
            torch.from_numpy(targets.reshape(-1))[use].to(self.device),
        )

    def save(self) -> None:
        saved = {"config": self.net.config, "net": self.mean.state_dict(), "table": self.table}
        torch.save(saved, f"{self.args.out}.partial")
        os.replace(f"{self.args.out}.partial", self.args.out)

    def train(self) -> None:
        began, step, seen = time.time(), 0, 0
        errors: list[float] = []
        spreads: list[float] = []
        while (done := (time.time() - began) / (3600 * self.args.hours)) < 1:
            for group in self.opt.param_groups:
                group["lr"] = self.args.lr * (0.5 * (1 + np.cos(np.pi * done)) + 0.01)
            obs, masks, targets = self.collect()
            order = torch.randperm(len(targets), device=self.device)
            for rows in order.split(self.args.batch):
                error = ((self.net(obs[rows], masks[rows])[1] - targets[rows]) ** 2).mean()
                self.opt.zero_grad()
                error.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()
                step += 1
                decay = min(0.999, step / (step + 10))
                with torch.no_grad():
                    for a, b in zip(self.mean.parameters(), self.net.parameters(), strict=True):
                        a.lerp_(b, 1 - decay)
                errors.append(error.item())
            spreads.append(float(targets.var()))
            seen += len(targets)
            if len(spreads) >= self.args.report:
                fit = 1 - np.mean(errors) / np.mean(spreads)
                print(
                    f"{time.time() - began:.0f}s {seen / 1e6:.1f}M explained {fit:.4f}", flush=True
                )
                errors, spreads = [], []
                self.save()
        self.save()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--hours", type=float, default=0.5)
    p.add_argument("--device", default="")
    p.add_argument("--net", default="columns", choices=["columns", "slots"])
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lam", type=float, default=0.9)
    p.add_argument("--explore", type=float, default=0.06)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--report", type=int, default=40)
    Critic(p.parse_args()).train()


if __name__ == "__main__":
    main()
