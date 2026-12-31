"""What is each habit of a Quoridor agent worth? Forbid it, and count the games that costs.

    python -m table_peak.analysis.quoridor_habits agent.pt habits.jsonl --pairs 150 --sims 100

How often an agent does something does not say whether it matters. Here a restricted copy, which
may not make some kind of move, plays the full agent. Overruling the agent always costs
something, so each restriction is compared with a control that is overruled equally often, but at
random moments.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from table_peak.agents import quoridor_search as qs
from table_peak.analysis.quoridor_games import KINDS, describe, openings
from table_peak.games.quoridor import fast
from table_peak.training.quoridor_az import evaluator, load
from table_peak.training.quoridor_exam import legal_actions

# Takes a position, its legal moves and their facts; returns which of them are forbidden.
Ban = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
HORIZONTAL, VERTICAL = KINDS.index("horizontal"), KINDS.index("vertical")


def no_wall_before(row: int) -> Ban:
    """No wall until the opponent has reached this row, counted from their own side."""
    return lambda s, moves, f: (f[:, 14] > 0) & (f[:, 3] < row)


def fence_at_home(s: np.ndarray, moves: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Horizontal walls along the mover's own home row, which is the opponent's goal."""
    n = int(s[fast.SIZE])
    row = (moves - n * n) % (n - 1) ** 2 // (n - 1)
    out: np.ndarray = (f[:, 14] == HORIZONTAL) & (row == (0 if s[fast.CURRENT] == 0 else n - 2))
    return out


HABITS: dict[str, Ban] = {
    **{f"no wall before row {r}": no_wall_before(r) for r in (3, 4, 5, 6, 7)},
    "no vertical walls": lambda s, moves, f: f[:, 14] == VERTICAL,
    "no horizontal walls": lambda s, moves, f: f[:, 14] == HORIZONTAL,
    "no fence at home": fence_at_home,
    "no walls that add no step": lambda s, moves, f: (f[:, 14] > 0) & (f[:, 9] <= f[:, 7]),
    "no walls that slow oneself": lambda s, moves, f: (f[:, 14] > 0) & (f[:, 8] > f[:, 6]),
    "always walk a shortest route": lambda s, moves, f: (f[:, 14] == 0) & (f[:, 8] >= f[:, 6]),
    "no sideways or backward step": lambda s, moves, f: (f[:, 14] == 0) & (f[:, 15] <= 0),
}


def restricted_moves(
    states: np.ndarray, moves: np.ndarray, policy: np.ndarray, ban: Ban | float,
    rng: np.random.Generator,
) -> np.ndarray:  # fmt: skip
    """The agent's moves, with forbidden ones replaced by its best allowed move."""
    out = moves.copy()
    for i, s in enumerate(states):
        if isinstance(ban, float):
            if rng.random() >= ban:
                continue
            legal = legal_actions(s)
            forbidden = legal == moves[i]
        else:
            if not ban(s, moves[i : i + 1], describe(s[None], moves[i : i + 1]))[0]:
                continue
            legal = legal_actions(s)
            forbidden = ban(s, legal, describe(np.repeat(s[None], len(legal), 0), legal))
        allowed = legal[~forbidden]
        if len(allowed):
            out[i] = allowed[np.argmax(policy[i, allowed])]
    return out


def contest(
    run: qs.Evaluator, ban: Ban | float, start: np.ndarray, sims: int, max_plies: int, seed: int
) -> tuple[np.ndarray, float]:
    """Restricted against full agent, every opening from both seats.

    Returns the restricted agent's result in each game, and how often it was overruled.
    """
    rng = np.random.default_rng(seed)
    now = np.concatenate([start, start])
    seat = np.repeat([0, 1], len(start))
    turns = overruled = 0
    while True:
        live = np.flatnonzero((now[:, fast.WINNER] < 0) & (now[:, fast.PLY] < max_plies))
        if not len(live):
            break
        moves, policy, _ = qs.search(now[live], run, sims, max_plies)
        mine = now[live, fast.CURRENT] == seat[live]
        played = moves.copy()
        played[mine] = restricted_moves(now[live][mine], moves[mine], policy[mine], ban, rng)
        turns += int(mine.sum())
        overruled += int((played != moves).sum())
        for g, a in zip(live, played, strict=True):
            fast.apply(now[g], a)
    winner = now[:, fast.WINNER]
    return np.where(winner < 0, 0.5, winner == seat), overruled / turns


def summary(points: np.ndarray) -> tuple[float, float]:
    """Mean and 95% margin; the two games from one opening count as one observation."""
    pairs = points.reshape(2, -1).mean(axis=0)
    return float(pairs.mean()), float(1.96 * pairs.std(ddof=1) / np.sqrt(len(pairs)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("agent")
    p.add_argument("out")
    p.add_argument("--pairs", type=int, default=150)
    p.add_argument("--sims", type=int, default=100)
    p.add_argument("--max-plies", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--only", nargs="*", default=list(HABITS))
    args = p.parse_args()
    net = load(args.agent)
    run = qs.cached(evaluator(net, "cpu"))
    rng = np.random.default_rng(args.seed)
    start = openings(args.pairs, net.config["size"], net.config["walls"], rng)
    for name in args.only:
        points, rate = contest(run, HABITS[name], start, args.sims, args.max_plies, args.seed)
        control, control_rate = contest(run, rate, start, args.sims, args.max_plies, args.seed)
        row = {
            "habit": name, "overruled": round(rate, 4), "score": summary(points),
            "control_overruled": round(control_rate, 4), "control_score": summary(control),
        }  # fmt: skip
        print(json.dumps(row), flush=True)
        with Path(args.out).open("a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
