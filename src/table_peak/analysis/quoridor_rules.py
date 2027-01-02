"""How much of a Quoridor agent fits in one line a person can compute?

    python -m table_peak.analysis.quoridor_rules agent.pt games.npz rules.json

Fits the chance of winning from a few countable quantities, on the agent's own games, then lets
that formula play by itself, looking one move ahead. The weights give exchange rates, such as how
many steps a wall in hand is worth; the matches show how much the formula leaves out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit, prange

from table_peak.agents import quoridor_search as qs
from table_peak.analysis.quoridor_games import openings, steps, worst_wall
from table_peak.games.quoridor import fast
from table_peak.training.quoridor_az import evaluator, load
from table_peak.training.quoridor_exam import Player, shortest_path_player

# Every quantity is "theirs minus mine" or "mine minus theirs", so that more is better.
FACTS = ("steps ahead", "walls ahead", "safer route", "my turn")
SETS = {
    "steps": ("steps ahead", "my turn"),
    "steps and walls": ("steps ahead", "my turn", "walls ahead"),
    "steps, walls and risk": ("steps ahead", "my turn", "walls ahead", "safer route"),
}


@njit(cache=True)
def _facts(s, me):
    other = 1 - me
    return (
        steps(s, other) - steps(s, me),
        s[fast.WALLS_LEFT + me] - s[fast.WALLS_LEFT + other],
        worst_wall(s, other) - worst_wall(s, me),
        1 if s[fast.CURRENT] == me else -1,
    )


@njit(cache=True, parallel=True)
def facts(states):
    """The countable quantities, seen from the player to move."""
    out = np.empty((len(states), 4))
    for i in prange(len(states)):
        out[i] = np.array(_facts(states[i], states[i][fast.CURRENT]), dtype=np.float64)
    return out


@njit(cache=True, parallel=True)
def _best(states, weights, noise):
    moves = np.empty(len(states), dtype=np.int64)
    for i in prange(len(states)):
        s = states[i]
        me = s[fast.CURRENT]
        mask = np.empty(fast.MAX_ACTIONS, dtype=np.bool_)
        fast.legal_mask(s, mask)
        best = -np.inf
        for a in np.flatnonzero(mask):
            t = s.copy()
            fast.apply(t, a)
            score = noise[i, a]
            if t[fast.WINNER] >= 0:
                score += 1e6
            else:
                values = _facts(t, me)
                for k in range(4):
                    score += weights[k] * values[k]
            if score > best:
                best, moves[i] = score, a
    return moves


def rule_player(weights: np.ndarray, rng: np.random.Generator) -> Player:
    """Plays the move after which the formula looks best. Ties are broken at random."""

    def play(states: np.ndarray) -> np.ndarray:
        noise = rng.random((len(states), fast.MAX_ACTIONS)) * 1e-6
        out: np.ndarray = _best(states, weights, noise)
        return out

    return play


def fit(x: np.ndarray, won: np.ndarray, rounds: int = 50) -> np.ndarray:
    """Logistic regression without intercept, by Newton's method."""
    w = np.zeros(x.shape[1])
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-x @ w))
        hessian = (x * (p * (1 - p))[:, None]).T @ x + 1e-6 * np.eye(len(w))
        w += np.linalg.solve(hessian, x.T @ (won - p))
    return w


def contest(a: Player, b: Player, start: np.ndarray, max_plies: int) -> np.ndarray:
    """Points of ``a``, every opening from both seats."""
    now = np.concatenate([start, start])
    seat = np.repeat([0, 1], len(start))
    while True:
        live = (now[:, fast.WINNER] < 0) & (now[:, fast.PLY] < max_plies)
        if not live.any():
            break
        mine = now[:, fast.CURRENT] == seat
        for player, turn in ((a, np.flatnonzero(live & mine)), (b, np.flatnonzero(live & ~mine))):
            if len(turn):
                for g, action in zip(turn, player(now[turn]), strict=True):
                    fast.apply(now[g], action)
    winner = now[:, fast.WINNER]
    return np.where(winner < 0, 0.5, winner == seat)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("agent")
    p.add_argument("games")
    p.add_argument("out")
    p.add_argument("--pairs", type=int, default=200)
    args = p.parse_args()
    data = np.load(args.games)
    x, won = facts(data["states"]), data["won"].astype(float)
    # Whole games are held out: positions of one game share their result.
    test = data["game"] % 5 == 0
    net = load(args.agent)
    run = qs.cached(evaluator(net, "cpu"))
    size, walls = net.config["size"], net.config["walls"]
    start = openings(args.pairs, size, walls, np.random.default_rng(100))
    rng = np.random.default_rng(0)

    def agent(sims: int) -> Player:
        return lambda states: qs.search(states, run, sims, 200)[0]

    report = {}
    for name, names in SETS.items():
        used = [FACTS.index(f) for f in names]
        w = fit(x[~test][:, used], won[~test])
        weights = np.zeros(4)
        weights[used] = w
        guess = (x[test] @ weights > 0) == (won[test] > 0.5)
        row = {
            "weights": dict(zip(FACTS, weights.round(3).tolist(), strict=True)),
            "winner_called": round(float(guess.mean()), 3),
        }
        player = rule_player(weights, rng)
        for rival, other in (
            ("shortest-path bot", shortest_path_player(rng)),
            ("agent without search", agent(0)),
            ("agent, 32 sims", agent(32)),
        ):
            points = contest(player, other, start, 200).reshape(2, -1).mean(axis=0)
            margin = 1.96 * points.std(ddof=1) / np.sqrt(len(points))
            row[f"score vs {rival}"] = (round(float(points.mean()), 3), round(float(margin), 3))
        report[name] = row
        print(name, json.dumps(row), flush=True)
    called = (data["value"][test] > 0) == (won[test] > 0.5)
    report["agent"] = {"winner_called": round(float(called.mean()), 3)}
    print("agent calls the winner", report["agent"])
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
