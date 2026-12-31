"""Exact solutions by retrograde analysis: whole games on 3x3 and 5x5, late games on any board.

A placed wall never comes back, so wall configurations form layers by number of walls. Layers
are solved from the fullest board to the empty one. Within one configuration only the pawns
move; those positions can repeat, so they are solved by increasing distance to the end, and
whatever is never reached is a draw (either side can avoid losing forever).

A value is a uint8, seen from the player to move:
  odd   win in that many plies
  even  loss in that many plies
  DRAW  neither side can force a win
  NONE  not a position of the game (same cell, finished game, or a pawn with no route)

Usage: ``solve(5, 2).value(state)`` with a ``fast`` state row, or ``solve_late(state)`` once few
walls are left in hand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from table_peak.games.quoridor import fast

DRAW = 0
NONE = 255
SLOW = 254  # longest representable distance; solve() refuses to go past it


@njit(cache=True)
def _fits(code, wall, m):
    """Whether ``wall`` (anchor, or anchor + m*m if vertical) overlaps no wall of ``code``."""
    mm = m * m
    anchor = wall % mm
    if (code >> anchor) & 1 or (code >> (anchor + mm)) & 1:
        return False
    vertical = wall >= mm
    gap, along = (m, anchor // m) if vertical else (1, anchor % m)
    if along > 0 and (code >> (wall - gap)) & 1:
        return False
    return not (along < m - 1 and (code >> (wall + gap)) & 1)


@njit(cache=True)
def _next_layer(codes, m):
    out = []
    for code in codes:
        # Adding walls in increasing order builds each configuration once.
        first = 0
        while code >> first:
            first += 1
        for wall in range(first, 2 * m * m):
            if _fits(code, wall, m):
                out.append(code | (1 << wall))
    return np.array(out, dtype=np.int64)


def layers(size: int, count: int) -> list[np.ndarray]:
    """Sorted codes of all non-overlapping configurations of 0, 1, ... ``count`` walls."""
    found = [np.zeros(1, dtype=np.int64)]
    for _ in range(count):
        if not len(found[-1]):
            break
        found.append(np.sort(_next_layer(found[-1], size - 1)))
    return found


@njit(cache=True)
def _solve_position_set(s, kids0, kids1, table):
    """Solve all pawn placements of one configuration and one split of the walls in hand.

    ``kids0`` and ``kids1`` hold the solved tables after player 0 or player 1 adds a wall.
    ``table`` is indexed [player to move, pawn 0, pawn 1].
    """
    n = s[fast.SIZE]
    cells = n * n
    dist0 = np.empty(fast.MAX_CELLS, dtype=np.int16)
    dist1 = np.empty(fast.MAX_CELLS, dtype=np.int16)
    fast.distances(s, 0, dist0)
    fast.distances(s, 1, dist1)

    # What wall moves alone offer: the fastest win, and the slowest loss if all of them lose.
    win = np.full((2, cells, cells), SLOW + 1, dtype=np.int16)
    loss = np.zeros((2, cells, cells), dtype=np.int16)  # -1: some wall avoids losing
    for player, kids in ((0, kids0), (1, kids1)):
        for k in range(len(kids)):
            for a in range(cells):
                for b in range(cells):
                    v = kids[k, 1 - player, a, b]
                    if v == NONE:
                        continue
                    if v == DRAW:
                        loss[player, a, b] = -1
                    elif v % 2 == 0:
                        loss[player, a, b] = -1
                        win[player, a, b] = min(win[player, a, b], v + 1)
                    elif loss[player, a, b] >= 0:
                        loss[player, a, b] = max(loss[player, a, b], v + 1)

    table[:] = NONE
    todo = np.empty((2 * cells * cells, 3), dtype=np.int16)
    moves = np.empty((2 * cells * cells, 5), dtype=np.int16)
    mask = np.empty(fast.MAX_ACTIONS, dtype=np.bool_)
    count = 0
    latest = 0
    for a in range(cells):
        for b in range(cells):
            if a == b or dist0[a] <= 0 or dist1[b] <= 0:
                continue
            s[fast.PAWN] = a
            s[fast.PAWN + 1] = b
            for player in (0, 1):
                table[player, a, b] = DRAW
                s[fast.CURRENT] = player
                mask[:cells] = False
                fast._pawn_moves(s, mask)
                goal = n - 1 if player == 0 else 0
                k = 0
                for cell in range(cells):
                    if mask[cell]:
                        if cell // n == goal:
                            table[player, a, b] = 1
                        moves[count, k] = cell
                        k += 1
                if table[player, a, b] == 1:
                    continue
                if k < 5:
                    moves[count, k] = -1
                todo[count, 0], todo[count, 1], todo[count, 2] = player, a, b
                count += 1
                if win[player, a, b] <= SLOW:
                    latest = max(latest, win[player, a, b])
                latest = max(latest, loss[player, a, b])

    # Pass d settles exactly the positions decided in d plies.
    depth = 1
    idle = 0
    while count and (depth <= latest or idle < 2):
        depth += 1
        if depth > SLOW:
            return False
        kept = 0
        for i in range(count):
            player, a, b = todo[i]
            settled = win[player, a, b] == depth
            loses = loss[player, a, b] >= 0
            for k in range(5):
                cell = moves[i, k]
                if cell < 0 or settled:
                    break
                v = table[1, cell, b] if player == 0 else table[0, a, cell]
                if v == DRAW or v >= depth:
                    loses = False
                elif v % 2 == 0:
                    settled = True
            if not settled and loses and loss[player, a, b] <= depth and depth % 2 == 0:
                settled = True
            if settled:
                table[player, a, b] = depth
            else:
                todo[kept] = todo[i]
                moves[kept] = moves[i]
                kept += 1
        idle = 0 if kept < count else idle + 1
        count = kept
    return True


@njit(cache=True, parallel=True)
def _solve_layer(size, codes, lefts, next_codes, next_tables, next_first, out):
    """Solve one layer. ``lefts`` lists player 0's walls in hand; ``next_first`` is the value
    of player 0's walls at index 0 of ``next_tables``'s second axis."""
    m = size - 1
    cells = size * size
    total = lefts[0, 0] + lefts[0, 1]
    ok = np.ones(len(codes), dtype=np.bool_)
    for i in prange(len(codes)):
        code = codes[i]
        s = np.empty(fast.ROW, dtype=np.int16)
        fast.reset(s, size, 0)
        for wall in range(2 * m * m):
            if (code >> wall) & 1:
                fast._toggle_wall(s, wall % (m * m), wall // (m * m))
        children = np.empty(2 * m * m, dtype=np.int64)
        count = 0
        if total > 0:
            for wall in range(2 * m * m):
                if _fits(code, wall, m):
                    children[count] = np.searchsorted(next_codes, code | (1 << wall))
                    count += 1
        for j in range(len(lefts)):
            left0, left1 = lefts[j]
            kids0 = np.empty((count if left0 > 0 else 0, 2, cells, cells), dtype=np.uint8)
            kids1 = np.empty((count if left1 > 0 else 0, 2, cells, cells), dtype=np.uint8)
            for k in range(len(kids0)):
                kids0[k] = next_tables[children[k], left0 - 1 - next_first]
            for k in range(len(kids1)):
                kids1[k] = next_tables[children[k], left0 - next_first]
            if not _solve_position_set(s, kids0, kids1, out[i, j]):
                ok[i] = False
    return ok.all()


def _splits(walls: int, placed: int) -> np.ndarray:
    total = 2 * walls - placed
    return np.array(
        [(a, total - a) for a in range(walls + 1) if 0 <= total - a <= walls], dtype=np.int64
    )


@dataclass
class Solution:
    """Values of every position with ``walls`` walls each (only the start if ``start_only``)."""

    size: int
    walls: int
    codes: list[np.ndarray]
    tables: list[np.ndarray]  # [configuration, split, player to move, pawn 0, pawn 1]

    def value(self, s: np.ndarray) -> int:
        """Value of a ``fast`` state for the player to move, who must still have to move."""
        mm = (self.size - 1) ** 2
        placed = s[fast.WALL : fast.WALL + mm]
        code = sum(1 << (int(a) + mm * (int(placed[a]) - 1)) for a in np.flatnonzero(placed))
        layer = len(np.flatnonzero(placed))
        i = int(np.searchsorted(self.codes[layer], code))
        first = int(_splits(self.walls, layer)[0, 0])
        j = int(s[fast.WALLS_LEFT]) - first
        pawns = int(s[fast.PAWN]), int(s[fast.PAWN + 1])
        return int(self.tables[layer][i, j, s[fast.CURRENT], pawns[0], pawns[1]])


def solve(size: int, walls: int, start_only: bool = False) -> Solution:
    """Solve the game with ``walls`` walls each. On 5x5, all values take 0.6 GB for 3 walls and
    several times more for each extra one; ``start_only`` frees each layer once it is used."""
    if size not in (3, 5):
        raise ValueError(f"only 3x3 and 5x5 are supported, got {size}")
    codes = layers(size, 2 * walls)
    cells = size * size
    tables: list[np.ndarray] = [np.empty(0)] * len(codes)
    for layer in reversed(range(len(codes))):
        lefts = _splits(walls, layer)
        out = np.empty((len(codes[layer]), len(lefts), 2, cells, cells), dtype=np.uint8)
        if layer + 1 < len(codes):
            next_codes, next_tables = codes[layer + 1], tables[layer + 1]
            next_first = int(_splits(walls, layer + 1)[0, 0])
        else:  # no walls left in hand, or no room for another one
            next_codes = np.empty(0, dtype=np.int64)
            next_tables = np.empty((0, 1, 2, cells, cells), dtype=np.uint8)
            next_first = 0
        if not _solve_layer(size, codes[layer], lefts, next_codes, next_tables, next_first, out):
            raise OverflowError("a forced win is longer than a uint8 can hold")
        tables[layer] = out
        if start_only and layer + 1 < len(codes):
            tables[layer + 1] = np.empty(0)
    return Solution(size, walls, codes, tables)


MAX_ADDED = 7  # walls that fit in a code of solve_late


@njit(cache=True)
def _place(base, code):
    """``base`` with the walls of ``code`` added. A code lists walls + 1, in base 256."""
    s = base.copy()
    n = s[fast.SIZE]
    mm = (n - 1) ** 2
    while code:
        wall = (code & 255) - 1
        s[fast.WALL + wall % mm] = 1 + wall // mm
        fast._toggle_wall(s, wall % mm, wall // mm)
        code >>= 8
    return s


@njit(cache=True)
def _open_walls(s):
    """Walls that overlap no other. Whether they shut a pawn in depends on the pawns."""
    m = s[fast.SIZE] - 1
    mm = m * m
    out = []
    for anchor in range(mm):
        if s[fast.WALL + anchor]:
            continue
        for vertical in (0, 1):
            gap, along = (m, anchor // m) if vertical else (1, anchor % m)
            if along > 0 and s[fast.WALL + anchor - gap] == 1 + vertical:
                continue
            if along < m - 1 and s[fast.WALL + anchor + gap] == 1 + vertical:
                continue
            out.append(anchor + vertical * mm)
    return np.array(out, dtype=np.int64)


@njit(cache=True)
def _with_wall(code, wall):
    """The code with one more wall, kept in increasing order so each set has one code."""
    low = 0
    shift = 0
    while code and (code & 255) - 1 < wall:
        low |= (code & 255) << shift
        shift += 8
        code >>= 8
    return low | (wall + 1) << shift | code << (shift + 8)


@njit(cache=True)
def _next_late_layer(base, codes):
    out = []
    for code in codes:
        for wall in _open_walls(_place(base, code)):
            out.append(_with_wall(code, wall))
    return np.unique(np.array(out, dtype=np.int64))


@njit(cache=True, parallel=True)
def _solve_late_layer(base, codes, lefts, next_codes, next_tables, next_first, out):
    cells = base[fast.SIZE] ** 2
    ok = np.ones(len(codes), dtype=np.bool_)
    for i in prange(len(codes)):
        s = _place(base, codes[i])
        walls = _open_walls(s) if lefts[0].sum() else np.empty(0, dtype=np.int64)
        children = np.empty(len(walls), dtype=np.int64)
        for k in range(len(walls)):
            children[k] = np.searchsorted(next_codes, _with_wall(codes[i], walls[k]))
        for j in range(len(lefts)):
            left0, left1 = lefts[j]
            kids0 = np.empty((len(walls) if left0 else 0, 2, cells, cells), dtype=np.uint8)
            kids1 = np.empty((len(walls) if left1 else 0, 2, cells, cells), dtype=np.uint8)
            for k in range(len(kids0)):
                kids0[k] = next_tables[children[k], left0 - 1 - next_first]
            for k in range(len(kids1)):
                kids1[k] = next_tables[children[k], left0 - next_first]
            if not _solve_position_set(s, kids0, kids1, out[i, j]):
                ok[i] = False
    return ok.all()


@dataclass
class LateSolution:
    """Every position that can follow ``base``, for any place of the pawns."""

    base: np.ndarray
    codes: list[np.ndarray]
    tables: list[np.ndarray]  # as in Solution

    def value(self, s: np.ndarray) -> int:
        mm = (int(s[fast.SIZE]) - 1) ** 2
        before, now = self.base[fast.WALL : fast.WALL + mm], s[fast.WALL : fast.WALL + mm]
        code = 0
        added = np.flatnonzero(before != now)
        for anchor in added:
            code = _with_wall(code, int(anchor) + mm * (int(now[anchor]) - 1))
        layer = len(added)
        i = int(np.searchsorted(self.codes[layer], code))
        first = int(_late_splits(self.base, layer)[0, 0])
        pawns = int(s[fast.PAWN]), int(s[fast.PAWN + 1])
        j = int(s[fast.WALLS_LEFT]) - first
        return int(self.tables[layer][i, j, s[fast.CURRENT], pawns[0], pawns[1]])


def _late_splits(base: np.ndarray, added: int) -> np.ndarray:
    most0, most1 = int(base[fast.WALLS_LEFT]), int(base[fast.WALLS_LEFT + 1])
    total = most0 + most1 - added
    return np.array(
        [(a, total - a) for a in range(most0 + 1) if 0 <= total - a <= most1], dtype=np.int64
    )


def solve_late(base: np.ndarray) -> LateSolution:
    """Solve everything that can follow ``base``. Two walls left in hand take about a second;
    each further one multiplies time and memory by up to the number of free wall slots."""
    left = int(base[fast.WALLS_LEFT] + base[fast.WALLS_LEFT + 1])
    if left > MAX_ADDED:
        raise ValueError(f"at most {MAX_ADDED} walls left in hand, got {left}")
    codes = [np.zeros(1, dtype=np.int64)]
    for _ in range(left):
        if not len(_open_walls(_place(base, codes[-1][0]))) and len(codes[-1]) == 1:
            break
        codes.append(_next_late_layer(base, codes[-1]))
    cells = int(base[fast.SIZE]) ** 2
    tables: list[np.ndarray] = [np.empty(0)] * len(codes)
    next_codes = np.empty(0, dtype=np.int64)
    next_tables = np.empty((0, 1, 2, cells, cells), dtype=np.uint8)
    next_first = 0
    for layer in reversed(range(len(codes))):
        lefts = _late_splits(base, layer)
        out = np.empty((len(codes[layer]), len(lefts), 2, cells, cells), dtype=np.uint8)
        if not _solve_late_layer(
            base, codes[layer], lefts, next_codes, next_tables, next_first, out
        ):
            raise OverflowError("a forced win is longer than a uint8 can hold")
        tables[layer] = out
        next_codes, next_tables, next_first = codes[layer], out, int(lefts[0, 0])
    return LateSolution(base.copy(), codes, tables)
