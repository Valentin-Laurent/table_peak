"""Gumbel AlphaZero search for Quoridor, over many games at once (numba).

Implements "Policy improvement by planning with Gumbel" (Danihelka et al., ICLR 2022): the root
considers a sampled set of moves and halves it as simulations are spent, inner nodes follow the
improved policy, and the training target is that improved policy rather than visit counts,
which carry little information at small budgets.

The network sees every position from the player to move, who always walks up the board.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numba import njit, prange

from table_peak.games.quoridor import fast

PLANES = 8
VISIT_BONUS = 50.0

# Takes planes [batch, PLANES, n, n]; returns policy logits [batch, actions] and values [batch],
# both for the player to move.
Evaluator = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def cached(evaluate: Evaluator) -> Evaluator:
    """Remembers every answer. Games and searches overlap a lot: this saves about two thirds of
    the network's work in self-play. Make a new one whenever the network changes."""
    known: dict[bytes, int] = {}
    logits: list[np.ndarray] = []
    values: list[float] = []

    def run(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # The first six planes hold the whole position; walls in hand are multiples of 0.2.
        codes = np.rint(planes[:, :6] * 5).astype(np.int8).reshape(len(planes), -1)
        where = np.empty(len(planes), dtype=np.int64)
        new = []
        for i, code in enumerate(codes):
            key = code.tobytes()
            if key not in known:
                known[key] = len(known)
                new.append(i)
            where[i] = known[key]
        if new:
            more_logits, more_values = evaluate(planes[new])
            logits.extend(more_logits)
            values.extend(more_values)
        return np.stack([logits[i] for i in where]), np.array([values[i] for i in where])

    return run


def num_actions(size: int) -> int:
    return size * size + 2 * (size - 1) ** 2


def _permutation(size: int, rows: bool) -> np.ndarray:
    m = size - 1
    cells = np.arange(size * size).reshape(size, size)
    walls = np.arange(m * m).reshape(m, m)
    axis = 0 if rows else 1
    flat = np.flip(walls, axis).ravel()
    return np.concatenate(
        [np.flip(cells, axis).ravel(), size * size + flat, size * size + m * m + flat]
    )


def turn_actions(size: int) -> np.ndarray:
    """Maps an action to the same one seen from the other side of the board, and back."""
    return _permutation(size, rows=True)


def mirror_actions(size: int) -> np.ndarray:
    """Maps an action to its left-right mirror image, and back."""
    return _permutation(size, rows=False)


@njit(cache=True)
def encode(s, planes):
    """Write the network's view of ``s`` into ``planes`` [PLANES, n, n]."""
    n = s[fast.SIZE]
    m = n - 1
    me = s[fast.CURRENT]
    planes[:] = 0
    dist = np.empty(fast.MAX_CELLS, dtype=np.int16)
    for k in range(2):
        player = me if k == 0 else 1 - me
        cell = s[fast.PAWN + player]
        row = cell // n if me == 0 else m - cell // n
        planes[k, row, cell % n] = 1
        planes[4 + k] = s[fast.WALLS_LEFT + player] * 0.2
        fast.distances(s, player, dist)
        for c in range(n * n):
            row = c // n if me == 0 else m - c // n
            planes[6 + k, row, c % n] = dist[c] / (2.0 * n)
    for anchor in range(m * m):
        kind = s[fast.WALL + anchor]
        if kind:
            row = anchor // m if me == 0 else m - 1 - anchor // m
            planes[1 + kind, row, anchor % m] = 1


def mirror_planes(planes: np.ndarray) -> np.ndarray:
    """Left-right mirror of a batch of encoded positions."""
    out = planes[..., ::-1].copy()
    out[:, 2:4, :, :-1] = planes[:, 2:4, :, -2::-1]
    out[:, 2:4, :, -1] = 0
    return out


@njit(cache=True)
def _improved_logits(logits, legal, value, visits, total):
    """Policy logits corrected by the search's values (completed Q-values)."""
    seen = visits > 0
    n = visits.sum()
    top = -np.inf
    for a in range(len(logits)):
        if legal[a]:
            top = max(top, logits[a])
    weight = 0.0
    mixed = 0.0
    for a in range(len(logits)):
        if seen[a]:
            p = np.exp(logits[a] - top)
            weight += p
            mixed += p * total[a] / visits[a]
    # The value of a move not tried yet: between the network's guess and what was found.
    default = (value + n * mixed / weight) / (1 + n) if n else value
    scale = VISIT_BONUS + visits.max()
    out = np.full(len(logits), -np.inf, dtype=np.float32)
    for a in range(len(logits)):
        if legal[a]:
            q = total[a] / visits[a] if seen[a] else default
            out[a] = logits[a] - top + scale * 0.5 * q
    return out


@njit(cache=True)
def _softmax(logits):
    p = np.exp(logits - logits.max())
    return p / p.sum()


def visit_schedule(considered: int, sims: int) -> np.ndarray:
    """How often a move must have been tried to be eligible, at each simulation."""
    out: list[int] = []
    rounds = max(1, int(np.ceil(np.log2(considered))))
    visits = 0
    width = considered
    while len(out) < sims:
        for _ in range(max(1, sims // (rounds * width))):
            out += [visits] * width
            visits += 1
        width = max(2, width // 2) if considered > 1 else 1
    return np.array(out[:sims], dtype=np.int64)


@njit(cache=True)
def _pick_root(logits, legal, value, visits, total, noise, wanted):
    improved = _improved_logits(logits, legal, value, visits, total) + noise
    best, best_score = -1, -np.inf
    for a in range(len(logits)):
        if legal[a] and visits[a] == wanted and improved[a] > best_score:
            best, best_score = a, improved[a]
    if best >= 0:
        return best
    # Fewer legal moves than planned: go on with the most promising.
    return int(np.argmax(improved))


@njit(cache=True)
def _pick_inner(logits, legal, value, visits, total):
    p = _softmax(_improved_logits(logits, legal, value, visits, total))
    n = visits.sum()
    best, best_score = -1, -np.inf
    for a in range(len(logits)):
        if legal[a]:
            score = p[a] - visits[a] / (1.0 + n)
            if score > best_score:
                best, best_score = a, score
    return best


@njit(cache=True, parallel=True)
def _descend(
    sim, wanted, noise, max_plies, states, logits, legal, values, visits, totals, kids,
    path_node, path_action, path_len, done, planes,
):  # fmt: skip
    for g in prange(len(states)):
        node = 0
        length = 0
        while True:
            args = (
                logits[g, node], legal[g, node], values[g, node],
                visits[g, node], totals[g, node],
            )  # fmt: skip
            a = _pick_root(*args, noise[g], wanted) if node == 0 else _pick_inner(*args)
            path_node[g, length] = node
            path_action[g, length] = a
            length += 1
            nxt = kids[g, node, a]
            if nxt < 0:
                leaf = sim + 1
                kids[g, node, a] = leaf
                s = states[g, leaf]
                s[:] = states[g, node]
                fast.apply(s, a)
                done[g, leaf] = s[fast.WINNER] >= 0 or s[fast.PLY] >= max_plies
                if done[g, leaf]:
                    winner = s[fast.WINNER] if s[fast.WINNER] >= 0 else fast.leader(s)
                    # After a win the winner is still the current player; the value is for the
                    # opponent, who would have been next.
                    ahead = s[fast.WINNER] < 0 and winner == s[fast.CURRENT]
                    values[g, leaf] = 1.0 if ahead else -1.0
                else:
                    fast.legal_mask(s, legal[g, leaf])
                    encode(s, planes[g])
                node = leaf
                break
            node = nxt
            if done[g, node]:
                break
        path_node[g, length] = node
        path_len[g] = length


@njit(cache=True, parallel=True)
def _back_up(
    sim, turn, out_logits, out_values, states, logits, values, visits, totals,
    path_node, path_action, path_len, done,
):  # fmt: skip
    for g in prange(len(states)):
        length = path_len[g]
        node = path_node[g, length]
        if node == sim + 1 and not done[g, node]:
            values[g, node] = out_values[g]
            flip = states[g, node, fast.CURRENT] == 1
            for a in range(len(turn)):
                logits[g, node, a] = out_logits[g, turn[a] if flip else a]
        v = values[g, node]
        for k in range(length - 1, -1, -1):
            v = -v
            visits[g, path_node[g, k], path_action[g, k]] += 1
            totals[g, path_node[g, k], path_action[g, k]] += v


@njit(cache=True, parallel=True)
def _finish(logits, legal, values, visits, totals, noise, moves, policy):
    for g in prange(len(moves)):
        improved = _improved_logits(
            logits[g, 0], legal[g, 0], values[g, 0], visits[g, 0], totals[g, 0]
        )
        policy[g] = _softmax(improved)
        most = visits[g, 0].max()
        best, best_score = -1, -np.inf
        for a in range(len(improved)):
            if legal[g, 0, a] and visits[g, 0, a] == most:
                score = improved[a] + noise[g, a]
                if score > best_score:
                    best, best_score = a, score
        moves[g] = best


@njit(cache=True, parallel=True)
def _prepare(states, legal, planes):
    for g in prange(len(states)):
        fast.legal_mask(states[g], legal[g])
        encode(states[g], planes[g])


def search(
    roots: np.ndarray,
    evaluate: Evaluator,
    sims: int,
    max_plies: int,
    rng: np.random.Generator | None = None,
    considered: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Search every root. Returns the moves to play, the improved policies and root values.

    With ``rng`` moves are sampled as in training; without it, play is deterministic. With no
    simulations, this is the raw network. Roots must not be finished games.

    Games reaching ``max_plies`` go to whoever is ahead in the race. Counting them as draws
    traps 9x9 training: early games all last too long, so every position looks drawn.
    """
    games = len(roots)
    size = int(roots[0, fast.SIZE])
    actions = num_actions(size)
    turn = turn_actions(size)
    shape = (games, sims + 1, actions)
    states = np.empty((games, sims + 1, fast.ROW), dtype=np.int16)
    logits = np.zeros(shape, dtype=np.float32)
    legal = np.zeros(shape, dtype=np.bool_)
    visits = np.zeros(shape, dtype=np.int32)
    totals = np.zeros(shape, dtype=np.float32)
    kids = np.full(shape, -1, dtype=np.int32)
    values = np.zeros(shape[:2], dtype=np.float32)
    done = np.zeros(shape[:2], dtype=np.bool_)
    path_node = np.empty((games, sims + 2), dtype=np.int32)
    path_action = np.empty((games, sims + 2), dtype=np.int32)
    path_len = np.empty(games, dtype=np.int32)
    planes = np.zeros((games, PLANES, size, size), dtype=np.float32)

    states[:, 0] = roots
    root_legal = np.empty((games, actions), dtype=np.bool_)
    _prepare(states[:, 0], root_legal, planes)
    legal[:, 0] = root_legal
    out_logits, out_values = (np.array(out, dtype=np.float32) for out in evaluate(planes))
    turned = roots[:, fast.CURRENT] == 1
    logits[:, 0] = np.where(turned[:, None], out_logits[:, turn], out_logits)
    values[:, 0] = out_values

    everyone = np.arange(games)
    noise = np.zeros((games, actions), dtype=np.float32)
    if rng is not None:
        noise = rng.gumbel(size=(games, actions)).astype(np.float32)
    for sim, wanted in enumerate(visit_schedule(considered, sims)):
        _descend(
            sim, wanted, noise, max_plies, states, logits, legal, values, visits, totals, kids,
            path_node, path_action, path_len, done, planes,
        )  # fmt: skip
        leaf = path_node[everyone, path_len]
        need = np.flatnonzero(~done[everyone, leaf])
        if len(need):
            out_logits[need], out_values[need] = evaluate(planes[need])
        _back_up(
            sim, turn, out_logits, out_values, states, logits, values, visits, totals,
            path_node, path_action, path_len, done,
        )  # fmt: skip
    moves = np.empty(games, dtype=np.int64)
    policy = np.empty((games, actions), dtype=np.float32)
    _finish(logits, legal, values, visits, totals, noise, moves, policy)
    spent = visits[:, 0].sum(axis=1)
    found = totals[:, 0].sum(axis=1)
    return moves, policy, (values[:, 0] + found) / (1 + spent)
