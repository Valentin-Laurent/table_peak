"""Fast Quoridor simulator for search and training (numba).

The pyspiel engine in ``state.py`` is the reference for the rules; this module trades its
readability for speed and adds smaller boards, which can be solved exactly. The two are
checked against each other in ``tests/games/quoridor/test_fast.py``.

One game is one int16 row, so a batch is a plain 2-D array and a copy is a memcpy.

Actions, on an n x n board with m = n - 1 (the reference engine's numbering when n = 9):
  row * n + col                pawn destination
  n*n + row * m + col          horizontal wall
  n*n + m*m + row * m + col    vertical wall

Player 0 starts on row 0 and wins on row n - 1; player 1 the reverse.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

MAX_SIZE = 9
MAX_CELLS = MAX_SIZE * MAX_SIZE
MAX_ANCHORS = (MAX_SIZE - 1) ** 2
MAX_ACTIONS = MAX_CELLS + 2 * MAX_ANCHORS

# Row layout
PAWN = 0  # one per player
WALLS_LEFT = 2  # one per player
CURRENT = 4
WINNER = 5  # -1 while the game is on
PLY = 6
SIZE = 7
OPEN = 8  # per cell, a bit for each direction that is neither walled nor off the board
WALL = OPEN + MAX_CELLS  # per anchor: 0 none, 1 horizontal, 2 vertical
ROW = WALL + MAX_ANCHORS

UP, DOWN, RIGHT, LEFT = 1, 2, 4, 8


@njit(cache=True)
def _step(d, n):
    return n if d == UP else -n if d == DOWN else 1 if d == RIGHT else -1


@njit(cache=True)
def _back(d):
    return d << 1 if d in (UP, RIGHT) else d >> 1


@njit(cache=True)
def reset(s, size, walls):
    s[:] = 0
    s[PAWN] = size // 2
    s[PAWN + 1] = (size - 1) * size + size // 2
    s[WALLS_LEFT] = s[WALLS_LEFT + 1] = walls
    s[WINNER] = -1
    s[SIZE] = size
    for row in range(size):
        for col in range(size):
            s[OPEN + row * size + col] = (
                (UP if row < size - 1 else 0)
                | (DOWN if row > 0 else 0)
                | (RIGHT if col < size - 1 else 0)
                | (LEFT if col > 0 else 0)
            )


def new_games(count: int, size: int = 9, walls: int = 10) -> np.ndarray:
    if not 3 <= size <= MAX_SIZE or size % 2 == 0:
        raise ValueError(f"size must be odd and between 3 and {MAX_SIZE}, got {size}")
    states = np.empty((count, ROW), dtype=np.int16)
    for s in states:
        reset(s, size, walls)
    return states


@njit(cache=True)
def _toggle_wall(s, anchor, vertical):
    """Close the two passages under a wall, or open them again."""
    n = s[SIZE]
    cell = anchor // (n - 1) * n + anchor % (n - 1)
    if vertical:
        a, b, near, far = cell, cell + n, RIGHT, LEFT
    else:
        a, b, near, far = cell, cell + 1, UP, DOWN
    across = _step(near, n)
    for c in (a, b):
        s[OPEN + c] ^= near
        s[OPEN + c + across] ^= far


@njit(cache=True)
def distances(s, player, dist):
    """Fill ``dist`` with each cell's walking distance to the player's goal row.

    Pawns are ignored, as in the rules' path condition. Cells with no route get -1.
    """
    n = s[SIZE]
    cells = n * n
    queue = np.empty(MAX_CELLS, dtype=np.int16)
    dist[:cells] = -1
    goal = (n - 1) * n if player == 0 else 0
    for i in range(n):
        dist[goal + i] = 0
        queue[i] = goal + i
    head, tail = 0, n
    while head < tail:
        cell = queue[head]
        head += 1
        for d in (UP, DOWN, RIGHT, LEFT):
            if s[OPEN + cell] & d:
                nxt = cell + _step(d, n)
                if dist[nxt] < 0:
                    dist[nxt] = dist[cell] + 1
                    queue[tail] = nxt
                    tail += 1


@njit(cache=True)
def leader(s):
    """Who would win a pure race from here: a way to settle games that are cut short."""
    dist = np.empty(MAX_CELLS, dtype=np.int16)
    steps = np.empty(2, dtype=np.int16)
    for player in (0, 1):
        distances(s, player, dist)
        steps[player] = dist[s[PAWN + player]]
    me = s[CURRENT]
    return me if steps[me] <= steps[1 - me] else 1 - me


@njit(cache=True)
def _reaches_goal(s, player):
    n = s[SIZE]
    seen = np.zeros(MAX_CELLS, dtype=np.bool_)
    stack = np.empty(MAX_CELLS, dtype=np.int16)
    goal_row = n - 1 if player == 0 else 0
    stack[0] = s[PAWN + player]
    seen[stack[0]] = True
    top = 1
    # The direction pushed last is tried first: head for the goal.
    order = (LEFT, RIGHT, DOWN, UP) if player == 0 else (LEFT, RIGHT, UP, DOWN)
    while top:
        top -= 1
        cell = stack[top]
        if cell // n == goal_row:
            return True
        for d in order:
            if s[OPEN + cell] & d:
                nxt = cell + _step(d, n)
                if not seen[nxt]:
                    seen[nxt] = True
                    stack[top] = nxt
                    top += 1
    return False


@njit(cache=True)
def _mark_route(s, player, route):
    """Mark, in ``route``, the passages used by one shortest path to the goal."""
    n = s[SIZE]
    dist = np.empty(MAX_CELLS, dtype=np.int16)
    distances(s, player, dist)
    cell = s[PAWN + player]
    while dist[cell] > 0:
        for d in (UP, DOWN, RIGHT, LEFT):
            if s[OPEN + cell] & d:
                nxt = cell + _step(d, n)
                if dist[nxt] == dist[cell] - 1:
                    route[cell] |= d
                    route[nxt] |= _back(d)
                    cell = nxt
                    break


@njit(cache=True)
def _pawn_moves(s, mask):
    n = s[SIZE]
    me = s[PAWN + s[CURRENT]]
    other = s[PAWN + 1 - s[CURRENT]]
    for d in (UP, DOWN, RIGHT, LEFT):
        if not s[OPEN + me] & d:
            continue
        nxt = me + _step(d, n)
        if nxt != other:
            mask[nxt] = True
        elif s[OPEN + other] & d:
            mask[other + _step(d, n)] = True
        else:
            for side in (RIGHT, LEFT) if d <= DOWN else (UP, DOWN):
                if s[OPEN + other] & side:
                    mask[other + _step(side, n)] = True


@njit(cache=True)
def legal_mask(s, mask):
    """Fill ``mask`` (length >= n*n + 2*m*m) with the current player's legal actions."""
    mask[:] = False
    if s[WINNER] >= 0:
        return
    _pawn_moves(s, mask)
    if s[WALLS_LEFT + s[CURRENT]] == 0:
        return
    n = s[SIZE]
    m = n - 1
    # A wall that leaves one route intact for each player cannot break the path condition,
    # so only the few walls that cut a route need a search.
    route = np.zeros((2, MAX_CELLS), dtype=np.int16)
    _mark_route(s, 0, route[0])
    _mark_route(s, 1, route[1])
    for row in range(m):
        for col in range(m):
            anchor = row * m + col
            if s[WALL + anchor]:
                continue
            cell = row * n + col
            for vertical in (0, 1):
                kind = 1 + vertical
                gap, along = (m, row) if vertical else (1, col)
                if along > 0 and s[WALL + anchor - gap] == kind:
                    continue
                if along < m - 1 and s[WALL + anchor + gap] == kind:
                    continue
                d, second = (RIGHT, cell + n) if vertical else (UP, cell + 1)
                ok = True
                for player in (0, 1):
                    if (route[player, cell] | route[player, second]) & d:
                        _toggle_wall(s, anchor, vertical)
                        ok = _reaches_goal(s, player)
                        _toggle_wall(s, anchor, vertical)
                        if not ok:
                            break
                mask[n * n + vertical * m * m + anchor] = ok


@njit(cache=True)
def apply(s, action):
    """Play ``action`` in place. Legality is the caller's responsibility."""
    n = s[SIZE]
    me = s[CURRENT]
    s[PLY] += 1
    if action < n * n:
        s[PAWN + me] = action
        if action // n == (n - 1 if me == 0 else 0):
            s[WINNER] = me
            return
    else:
        m = n - 1
        index = action - n * n
        vertical = index // (m * m)
        anchor = index % (m * m)
        s[WALL + anchor] = 1 + vertical
        _toggle_wall(s, anchor, vertical)
        s[WALLS_LEFT + me] -= 1
    s[CURRENT] = 1 - me


@njit(cache=True)
def perft(s, depth):
    """Count the move sequences of length ``depth``, the usual move generator check."""
    if depth == 0:
        return 1
    mask = np.empty(MAX_ACTIONS, dtype=np.bool_)
    legal_mask(s, mask)
    if depth == 1:
        return mask.sum()
    total = 0
    for action in np.flatnonzero(mask):
        child = s.copy()
        apply(child, action)
        total += perft(child, depth - 1)
    return total


@njit(cache=True, parallel=True)
def random_games(states, seed, max_plies):
    """Play every game to the end, or to ``max_plies``, with uniformly random legal moves."""
    for g in prange(len(states)):
        np.random.seed(seed + g)
        s = states[g]
        mask = np.empty(MAX_ACTIONS, dtype=np.bool_)
        while s[WINNER] < 0 and s[PLY] < max_plies:
            legal_mask(s, mask)
            actions = np.flatnonzero(mask)
            apply(s, actions[np.random.randint(len(actions))])
