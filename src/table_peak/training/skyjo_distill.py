"""Teach a Skyjo policy to play as its lookahead does (one round of expert iteration).

python -m table_peak.training.skyjo_distill --agent last.pt --critic critic.pt --out new.pt
"""

from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import torch

from table_peak.agents.skyjo_bots import HEURISTIC, rate
from table_peak.agents.skyjo_lookahead import Lookahead
from table_peak.games.skyjo.fast import SLOTS, new_games
from table_peak.training import skyjo_env as env
from table_peak.training.skyjo_ppo import REWARD_SCALE, load, match, pick_device


def distill(args: argparse.Namespace) -> None:
    device = args.device or pick_device()
    teacher, table = load(args.agent, device)
    critic, _ = load(args.critic, device)
    look = Lookahead(teacher, table, REWARD_SCALE, critic=critic)
    net = copy.deepcopy(teacher)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    states, rngs = new_games(np.random.default_rng(time.time_ns()).integers(1 << 62, size=512))
    n = len(states)
    pick = np.random.default_rng(int(rngs[0, 0]))
    rewards, dones = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.bool_)
    results = np.zeros((n, 3), dtype=np.int64)
    memory: list[tuple[torch.Tensor, ...]] = []
    began, reported, lessons = time.time(), 0.0, 0
    while (spent := time.time() - began) < 3600 * args.hours:
        for group in opt.param_groups:
            group["lr"] = args.lr * max(1 - spent / (3600 * args.hours), 0.02)
        best, obs, masks, q = look.lessons(states, rngs)
        orders = np.zeros((n, SLOTS), dtype=np.int64)
        own_masks = np.zeros((n, masks.shape[1]), dtype=np.bool_)
        env.encode_batch(states, np.zeros((n, env.OBS_SIZE), dtype=np.float32), own_masks, orders)
        noise = np.where(own_masks, pick.random(own_masks.shape), -1.0).argmax(1)
        action = np.where(pick.random(n) < args.explore, noise, best.argmax(1))
        env.step_batch(states, rngs, action, orders, table, rewards, dones, results)

        keep = np.isfinite(q).sum(1) > 1  # nothing to learn where only one move is examined
        aim = torch.from_numpy(q[keep] / args.temperature).softmax(-1).float()
        memory.append((torch.from_numpy(obs[keep]), torch.from_numpy(masks[keep]), aim))
        lessons += int(keep.sum())
        if len(memory) > args.memory:
            memory.pop(int(pick.integers(len(memory) - 1)))
        for _ in range(args.updates):
            o, m, a = (x.to(device) for x in memory[int(pick.integers(len(memory)))])
            loss = -(a * net(o, m)[0].log_softmax(-1).clamp(min=-50)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if spent - reported > args.report:
            reported = spent
            print(
                f"{spent:.0f}s {lessons / 1e6:.2f}M lessons, vs heuristic",
                rate(match(net, HEURISTIC, 2000)),
                flush=True,
            )
    # The value head was not trained here, so only the policy of this file is meaningful.
    torch.save(
        {"config": net.config, "net": net.state_dict(), "table": table}, args.out + ".partial"
    )
    os.replace(args.out + ".partial", args.out)
    print("saved; vs heuristic", rate(match(net, HEURISTIC, 5000, seed=5_000_000_000)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", required=True)
    p.add_argument("--critic", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--hours", type=float, default=0.33)
    p.add_argument("--device", default="")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--temperature", type=float, default=0.02)
    p.add_argument("--explore", type=float, default=0.03)
    p.add_argument("--memory", type=int, default=400)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--report", type=float, default=240)
    distill(p.parse_args())


if __name__ == "__main__":
    main()
