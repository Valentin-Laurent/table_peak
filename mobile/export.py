"""Export trained agents to the phone app, with positions to test the app's port against.

    python mobile/export.py --quoridor 9:/path/to/9x9.pt     # any of 5, 7 and 9
    python mobile/export.py --skyjo

A weights file is a JSON header (its length first, as uint32) and then float16 numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from table_peak.agents import quoridor_search as qs
from table_peak.agents import skyjo_neural
from table_peak.games.quoridor import fast as qf
from table_peak.games.skyjo import fast as sf
from table_peak.training import quoridor_az
from table_peak.training.skyjo_env import _real_action

HERE = Path(__file__).parent
QUORIDOR_CAP = {5: 100, 7: 100, 9: 120}  # as in training


def write(name: str, header: dict[str, Any], arrays: list[np.ndarray]) -> None:
    data = np.concatenate([a.ravel() for a in arrays]).astype("<f2")
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 4)
    out = HERE / "weights" / f"{name}.bin"
    out.write_bytes(np.uint32(len(head)).tobytes() + head + data.tobytes())
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")


def fixture(name: str, data: Any) -> None:
    (HERE / "tests" / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")))


# --- Skyjo


def export_skyjo() -> None:
    saved = torch.load(skyjo_neural.WEIGHTS, map_location="cpu", weights_only=True)
    if saved["config"] != {"kind": "columns", "width": 256, "depth": 2, "token": 64, "gifts": True}:
        raise ValueError(f"js/skyjo-agent.js does not know this network: {saved['config']}")
    shapes = {k: list(v.shape) for k, v in saved["net"].items()}
    write("skyjo", {"tensors": shapes}, [v.float().numpy() for v in saved["net"].values()])

    rounds = []
    rng = np.random.default_rng(0)
    net = skyjo_neural.load_net()
    for game in range(30):
        states, rngs = sf.new_games([game], setup=game % 4)
        s = states[0]
        s[sf.TOTAL : sf.TOTAL + 2] = rng.integers(-5, 90, 2)
        start = s.copy()
        moves, choices = [], []
        while s[sf.PHASE] != sf.ROUND_OVER and s[sf.DECK_LEFT] > 0:
            obs, mask, order = skyjo_neural.observe(s)
            with torch.no_grad():
                logits, value = net(torch.from_numpy(obs), torch.from_numpy(mask))
            choice = int(_real_action(int(logits.argmax()), order[0]))
            choices.append([choice, round(float(value), 4)])
            legal = [a for a in range(sf.NUM_ACTIONS) if sf.is_legal(s, a)]
            move = choice if rng.random() < 0.7 else int(rng.choice(legal))
            moves.append(move)
            sf.step(s, move, rngs[0])
        players = [slice(p * sf.SLOTS, (p + 1) * sf.SLOTS) for p in (0, 1)]
        rounds.append(
            {
                "val": [start[sf.VAL :][p].tolist() for p in players],
                "status": [start[sf.STATUS :][p].tolist() for p in players],
                "deck": start[sf.DECK : sf.DECK + start[sf.DECK_LEFT]].tolist(),
                "pile": start[sf.PILE : sf.PILE + start[sf.PILE_SIZE]].tolist(),
                "totals": start[sf.TOTAL : sf.TOTAL + 2].tolist(),
                "current": int(start[sf.CURRENT]),
                "moves": moves,
                "choices": choices,
                "over": bool(s[sf.PHASE] == sf.ROUND_OVER),
                "scores": s[sf.SCORE : sf.SCORE + 2].tolist(),
                "end_status": [s[sf.STATUS :][p].tolist() for p in players],
                "end_pile": s[sf.PILE : sf.PILE + s[sf.PILE_SIZE]].tolist(),
            }
        )
    fixture("skyjo", rounds)


# --- Quoridor


def _folded(conv: Any, norm: Any) -> list[np.ndarray]:
    """A convolution with its batch norm folded in, as [neighbour][in][out] and biases."""
    scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
    kernel = conv.weight * scale[:, None, None, None]
    return [_kernel(kernel), (norm.bias - norm.running_mean * scale).detach().numpy()]


def _kernel(weight: torch.Tensor) -> np.ndarray:
    out: np.ndarray = weight.detach().permute(2, 3, 1, 0).contiguous().numpy()
    return out


def _dense(layer: Any) -> list[np.ndarray]:
    weight = layer.weight.detach().flatten(1)
    return [weight.T.contiguous().numpy(), layer.bias.detach().numpy()]


def export_quoridor(size: int, checkpoint: str) -> None:
    net = quoridor_az.load(checkpoint).to(memory_format=torch.contiguous_format)
    config = net.config
    if config["size"] != size or config["width"] != 64:
        raise ValueError(f"unexpected network: {config}")
    cap = QUORIDOR_CAP[size]
    arrays = [_kernel(net.stem.weight), net.stem.bias.detach().numpy()]
    for block in net.body:
        arrays += _folded(block.a, block.norm_a) + _folded(block.b, block.norm_b)
    arrays += _dense(net.policy) + _dense(net.policy_out)
    arrays += _dense(net.value) + _dense(net.value_out[0]) + _dense(net.value_out[2])
    header = {"size": size, "walls": config["walls"], "blocks": config["blocks"], "cap": cap}
    write(f"quoridor{size}", header, arrays)

    evaluate = _evaluator(net)
    rng = np.random.default_rng(0)
    games = []
    for _ in range(8):
        s = qf.new_games(1, size, config["walls"])[0]
        plies = []
        while s[qf.WINNER] < 0 and s[qf.PLY] < 60:
            mask = np.zeros(qs.num_actions(size), dtype=np.bool_)
            qf.legal_mask(s, mask)
            raw, _, value = _search(s, evaluate, 0, cap)
            searched, _, _ = _search(s, evaluate, 32, cap)
            legal = np.flatnonzero(mask)
            move = searched if rng.random() < 0.6 else int(rng.choice(legal))
            plies.append([move, len(legal), int(legal.sum()), raw, round(value, 4), searched])
            qf.apply(s, move)
        games.append({"plies": plies, "winner": int(s[qf.WINNER])})
    fixture(f"quoridor{size}", games)


def _evaluator(net: Any) -> qs.Evaluator:
    """In full precision, unlike the trainer's."""

    @torch.inference_mode()
    def run(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        policy, value = net(torch.from_numpy(planes))
        return policy.numpy(), value.numpy()

    return run


def _search(s: np.ndarray, evaluate: Any, sims: int, cap: int) -> tuple[int, np.ndarray, float]:
    moves, policy, values = qs.search(s[None], evaluate, sims, cap)
    return int(moves[0]), policy[0], float(values[0])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skyjo", action="store_true")
    p.add_argument("--quoridor", nargs="*", default=[], metavar="SIZE:CHECKPOINT")
    args = p.parse_args()
    if args.skyjo:
        export_skyjo()
    for item in args.quoridor:
        size, checkpoint = item.split(":", 1)
        export_quoridor(int(size), checkpoint)


if __name__ == "__main__":
    main()
