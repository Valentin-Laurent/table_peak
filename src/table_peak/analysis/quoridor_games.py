"""Games of a Quoridor agent against itself, and what each move did to the race.

    python -m table_peak.analysis.quoridor_games agent.pt games.npz --games 400 --sims 200

A network cannot be read directly, but its games can. Every position is stored with the move the
agent chose, how good it thought its position was, and the measures a person would use: steps to
the goal, walls in hand, and how much each wall lengthened each route.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from numba import njit

from table_peak.agents import quoridor_search as qs
from table_peak.games.quoridor import fast
from table_peak.training.quoridor_az import evaluator, load
from table_peak.training.quoridor_exam import _varied_position


@njit(cache=True)
def steps(s, player):
    """Walking distance of a player to the goal row."""
    dist = np.empty(fast.MAX_CELLS, dtype=np.int16)
    fast.distances(s, player, dist)
    return dist[s[fast.PAWN + player]]


@njit(cache=True)
def worst_wall(s, victim):
    """The most steps one wall of the other player can add to the victim's route, now."""
    t = s.copy()
    t[fast.CURRENT] = 1 - victim
    if t[fast.WALLS_LEFT + 1 - victim] == 0:
        return 0
    n = t[fast.SIZE]
    m = n - 1
    mask = np.empty(fast.MAX_ACTIONS, dtype=np.bool_)
    fast.legal_mask(t, mask)
    # Only a wall across the present shortest route can lengthen it.
    route = np.zeros(fast.MAX_CELLS, dtype=np.int16)
    fast._mark_route(t, victim, route)
    before = steps(t, victim)
    worst = 0
    for anchor in range(m * m):
        cell = anchor // m * n + anchor % m
        for vertical in (0, 1):
            if not mask[n * n + vertical * m * m + anchor]:
                continue
            d, second = (fast.RIGHT, cell + n) if vertical else (fast.UP, cell + 1)
            if not (route[cell] | route[second]) & d:
                continue
            fast._toggle_wall(t, anchor, vertical)
            worst = max(worst, steps(t, victim) - before)
            fast._toggle_wall(t, anchor, vertical)
    return worst


@njit(cache=True)
def retreat(s, player):
    """Fewest steps away from the goal on a shortest route: how far the player must turn back."""
    n = s[fast.SIZE]
    dist = np.empty(fast.MAX_CELLS, dtype=np.int16)
    fast.distances(s, player, dist)
    away = fast.DOWN if player == 0 else fast.UP
    back = np.zeros(fast.MAX_CELLS, dtype=np.int16)
    for far in range(1, dist[s[fast.PAWN + player]] + 1):
        for cell in range(n * n):
            if dist[cell] != far:
                continue
            best = 99
            for d in (fast.UP, fast.DOWN, fast.RIGHT, fast.LEFT):
                nxt = cell + fast._step(d, n)
                if s[fast.OPEN + cell] & d and dist[nxt] == far - 1:
                    best = min(best, back[nxt] + (d == away))
            back[cell] = best
    return back[s[fast.PAWN + player]]


# Columns of ``describe``, all seen from the player to move, before and after the move.
COLUMNS = (
    "me", "ply", "my_row", "their_row", "my_walls", "their_walls",
    "my_steps", "their_steps", "my_steps_after", "their_steps_after",
    "my_risk", "their_risk", "my_risk_after", "their_risk_after",
    "kind", "forward", "their_retreat", "their_retreat_after",
)  # fmt: skip
KINDS = ("pawn", "horizontal", "vertical")


@njit(cache=True)
def describe(states, moves):
    out = np.zeros((len(states), 18), dtype=np.int16)
    for i in range(len(states)):
        s = states[i]
        n = s[fast.SIZE]
        me = s[fast.CURRENT]
        other = 1 - me
        rows = s[fast.PAWN + me] // n, s[fast.PAWN + other] // n
        # Rows are counted from each player's own side, starting at 1.
        out[i, 0], out[i, 1] = me, s[fast.PLY]
        out[i, 2] = 1 + (rows[0] if me == 0 else n - 1 - rows[0])
        out[i, 3] = 1 + (rows[1] if me == 1 else n - 1 - rows[1])
        out[i, 4], out[i, 5] = s[fast.WALLS_LEFT + me], s[fast.WALLS_LEFT + other]
        out[i, 6], out[i, 7] = steps(s, me), steps(s, other)
        out[i, 10], out[i, 11] = worst_wall(s, me), worst_wall(s, other)
        out[i, 16] = retreat(s, other)
        t = s.copy()
        fast.apply(t, moves[i])
        out[i, 17] = retreat(t, other)
        out[i, 8], out[i, 9] = steps(t, me), steps(t, other)
        out[i, 12], out[i, 13] = worst_wall(t, me), worst_wall(t, other)
        if moves[i] >= n * n:
            out[i, 14] = 1 + (moves[i] - n * n) // ((n - 1) * (n - 1))
        else:
            ahead = moves[i] // n - rows[0]
            out[i, 15] = ahead if me == 0 else -ahead
    return out


def openings(count: int, size: int, walls: int, rng: np.random.Generator) -> np.ndarray:
    """Starts after 0 to 8 half-random plies. From the usual start the agent repeats one opening,
    and hundreds of its games would then say little more than one."""
    out: list[np.ndarray] = []
    while len(out) < count:
        s = _varied_position(size, walls, int(rng.integers(0, 9)), rng)
        if s is not None:
            s[fast.PLY] = 0
            out.append(s)
    return np.stack(out)


def play(
    run: qs.Evaluator, start: np.ndarray, sims: int, max_plies: int, seed: int, varied: int = 12
) -> dict[str, np.ndarray]:
    """Self-play. The first ``varied`` plies are sampled among good moves, so games differ."""
    rng = np.random.default_rng(seed)
    now = start.copy()
    rows: list[tuple[np.ndarray, ...]] = []
    while True:
        live = np.flatnonzero((now[:, fast.WINNER] < 0) & (now[:, fast.PLY] < max_plies))
        if not len(live):
            break
        sampled = now[live[0], fast.PLY] < varied
        moves, _, value = qs.search(now[live], run, sims, max_plies, rng if sampled else None)
        rows.append((live, now[live].copy(), moves, value))
        for g, a in zip(live, moves, strict=True):
            fast.apply(now[g], a)
    game, states, moves, value = (np.concatenate(c) for c in zip(*rows, strict=True))
    order = np.lexsort((states[:, fast.PLY], game))
    game, states, moves, value = game[order], states[order], moves[order], value[order]
    winner = now[:, fast.WINNER]
    return {
        "game": game, "states": states, "moves": moves, "value": value,
        "winner": winner, "won": winner[game] == states[:, fast.CURRENT],
        "facts": describe(states, moves),
    }  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("agent")
    p.add_argument("out")
    p.add_argument("--mixed", action="store_true", help="start from half-random openings")
    p.add_argument("--games", type=int, default=400)
    p.add_argument("--sims", type=int, default=200)
    p.add_argument("--max-plies", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    net = load(args.agent)
    begin = time.time()
    size, walls = net.config["size"], net.config["walls"]
    if args.mixed:
        start = openings(args.games, size, walls, np.random.default_rng(args.seed))
    else:
        start = fast.new_games(args.games, size, walls)
    data = play(qs.cached(evaluator(net, "cpu")), start, args.sims, args.max_plies, args.seed)
    np.savez_compressed(args.out, allow_pickle=False, **data)
    print(f"{args.games} games, {len(data['moves'])} positions, {time.time() - begin:.0f} s")


if __name__ == "__main__":
    main()
