"""Teach a Skyjo policy to play as its lookahead does (one round of expert iteration).

python -m table_peak.training.skyjo_distill --agent last.pt --out new.pt --plant 0.5

Self-play can leave a policy so sure of a mistake that it never tries the alternative, and so
never learns better. The lookahead examines every move, so it can teach what the policy has
ruled out. ``--plant`` shows both of them positions that self-play no longer reaches. The
result can be trained further: copy it to a run folder as ``last.pt``.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from table_peak.agents.skyjo_bots import HEURISTIC, rate
from table_peak.agents.skyjo_lookahead import Lookahead
from table_peak.games.skyjo.fast import SLOTS, new_games
from table_peak.training import skyjo_env as env
from table_peak.training.skyjo_ppo import (
    REWARD_SCALE,
    add_gifts,
    build,
    load,
    match,
    pick_device,
)


def distill(args: argparse.Namespace) -> None:
    device = args.device or pick_device()
    teacher, table = load(args.agent, device)
    critic = load(args.critic, device)[0] if args.critic else teacher
    look = Lookahead(teacher, table, REWARD_SCALE, critic=critic, keep=args.keep)
    saved = torch.load(args.agent, map_location="cpu", weights_only=False)
    if args.gifts:
        add_gifts(saved)
    net = build(saved["config"]).to(device)
    net.load_state_dict(saved["net"])
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    states, rngs = new_games(np.random.default_rng(time.time_ns()).integers(1 << 62, size=512))
    n = len(states)
    pick = np.random.default_rng(int(rngs[0, 0]))
    rewards, dones = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.bool_)
    results = np.zeros((n, 3), dtype=np.int64)
    planted = np.zeros(n, dtype=np.bool_)
    env.plant_pairs(states, rngs, np.ones(n, dtype=np.bool_), planted, args.plant)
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
        env.plant_pairs(states, rngs, dones, planted, args.plant)

        keep = np.isfinite(q).sum(1) > 1  # nothing to learn where only one move is examined
        aim = torch.from_numpy(q[keep] / args.temperature).softmax(-1).float()
        o, m = torch.from_numpy(obs[keep]), torch.from_numpy(masks[keep])
        with torch.no_grad():
            logits, value = (x.cpu() for x in teacher(o.to(device), m.to(device)))
        if args.blatant > 0:
            # Where the lookahead gains little over the policy's move, keep the policy.
            gain = q[keep].max(1) - q[keep][np.arange(len(o)), logits.argmax(-1).numpy()]
            fine = torch.from_numpy(gain < args.blatant)
            aim = torch.where(fine[:, None], logits.softmax(-1), aim)
        memory.append((o, m, aim, value))
        lessons += int(keep.sum())
        if len(memory) > args.memory:
            memory.pop(int(pick.integers(len(memory) - 1)))
        for _ in range(args.updates):
            o, m, a, v = (x.to(device) for x in memory[int(pick.integers(len(memory)))])
            logits, mine = net(o, m)
            # Learn the lookahead's moves, and keep the value head as it was.
            loss = -(a * logits.log_softmax(-1).clamp(min=-50)).sum(-1).mean()
            loss = loss + 0.5 * ((mine - v) ** 2).mean()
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
    torch.save({**saved, "net": net.state_dict()}, args.out + ".partial")
    os.replace(args.out + ".partial", args.out)
    print("saved; vs heuristic", rate(match(net, HEURISTIC, 5000, seed=5_000_000_000)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", required=True)
    p.add_argument("--critic", default="", help="judge of positions; by default the agent's own")
    p.add_argument("--plant", type=float, default=0.0, help="rounds that start with a pair")
    p.add_argument("--gifts", action="store_true", help="let the network see gifts: see ColumnNet")
    p.add_argument("--blatant", type=float, default=0.0, help="correct only mistakes this big")
    p.add_argument("--keep", type=float, default=0.02, help="skip moves less likely than this")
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
