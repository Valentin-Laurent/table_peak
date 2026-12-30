"""Tune the Skyjo heuristic's weights by evolution, against a growing set of past winners.

python -m table_peak.training.skyjo_tune --generations 30
"""

from __future__ import annotations

import argparse

import numpy as np

from table_peak.agents.skyjo_bots import START_WEIGHTS, WEIGHT_NAMES, duel, rate

SPREAD = np.array([0.0, 0.15, 1.0, 0.7, 0.2, 2.0, 5.0, 0.5])


def tune(generations: int, population: int, pairs: int, seed: int = 0) -> np.ndarray:
    pick = np.random.default_rng(seed)
    centre, spread = START_WEIGHTS.copy(), SPREAD.copy()
    rivals = [START_WEIGHTS.copy()]
    for g in range(generations):
        candidates = centre + spread * pick.standard_normal((population, len(centre)))
        candidates[0] = centre
        # Every candidate meets the same deals and the same rivals (common random numbers).
        first = 10_000_000 + g * pairs
        scores = np.array(
            [
                np.mean([duel(c, r, pairs, seed=first)[0].mean() for r in rivals[-3:]])
                for c in candidates
            ]
        )
        elite = candidates[np.argsort(-scores)[: population // 4]]
        centre = 0.5 * centre + 0.5 * elite.mean(0)
        spread = 0.7 * spread + 0.3 * np.maximum(elite.std(0), 0.05 * SPREAD)
        if g % 5 == 4:
            rivals.append(centre.copy())
        print(
            g,
            f"best {scores.max():.3f} centre {scores[0]:.3f}",
            np.round(centre[1:], 2),
            flush=True,
        )
    return centre


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--pairs", type=int, default=600)
    args = parser.parse_args()
    best = tune(args.generations, args.population, args.pairs)
    print(dict(zip(WEIGHT_NAMES, np.round(best[1:], 3).tolist(), strict=True)))
    print("vs start:", rate(duel(best, START_WEIGHTS, 5000)[0]))
