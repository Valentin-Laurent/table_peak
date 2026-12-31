// Quoridor rules: a port of src/table_peak/games/quoridor/fast.py, with the same numbering.
// On an n x n board with m = n - 1, a move is a destination cell (row * n + col), or
// n*n + row * m + col for a horizontal wall, or n*n + m*m + row * m + col for a vertical one.
// Player 0 starts on row 0 and wins on row n - 1; player 1 the reverse.

export const NORTH = 1, SOUTH = 2, EAST = 4, WEST = 8;
const DIRECTIONS = [NORTH, SOUTH, EAST, WEST];

const shift = (d, n) => (d === NORTH ? n : d === SOUTH ? -n : d === EAST ? 1 : -1);
export const countMoves = (n) => n * n + 2 * (n - 1) ** 2;

export function start(n, walls) {
  const open = new Uint8Array(n * n);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++)
      open[r * n + c] =
        (r < n - 1 ? NORTH : 0) | (r > 0 ? SOUTH : 0) | (c < n - 1 ? EAST : 0) | (c > 0 ? WEST : 0);
  return {
    n,
    pawn: [n >> 1, (n - 1) * n + (n >> 1)],
    left: [walls, walls],
    current: 0,
    winner: -1,
    ply: 0,
    open, // per cell, the directions that are neither walled nor off the board
    wall: new Uint8Array((n - 1) ** 2), // per crossing: 0 none, 1 horizontal, 2 vertical
  };
}

export const copy = (s) => ({
  ...s, pawn: [...s.pawn], left: [...s.left], open: s.open.slice(), wall: s.wall.slice(),
});

function toggleWall(s, anchor, vertical) {
  const { n, open } = s;
  const a = Math.floor(anchor / (n - 1)) * n + (anchor % (n - 1));
  const [b, near, far] = vertical ? [a + n, EAST, WEST] : [a + 1, NORTH, SOUTH];
  for (const c of [a, b]) {
    open[c] ^= near;
    open[c + shift(near, n)] ^= far;
  }
}

/** Every cell's walking distance to the player's goal, pawns ignored; -1 if cut off. */
export function distances(s, player) {
  const { n, open } = s;
  const dist = new Int16Array(n * n).fill(-1);
  const queue = [];
  const goal = player === 0 ? (n - 1) * n : 0;
  for (let i = 0; i < n; i++) {
    dist[goal + i] = 0;
    queue.push(goal + i);
  }
  for (let head = 0; head < queue.length; head++) {
    const cell = queue[head];
    for (const d of DIRECTIONS) {
      const next = cell + shift(d, n);
      if (open[cell] & d && dist[next] < 0) {
        dist[next] = dist[cell] + 1;
        queue.push(next);
      }
    }
  }
  return dist;
}

/** Who would win a pure race from here. */
export function leader(s) {
  const me = s.current;
  const steps = [0, 1].map((p) => distances(s, p)[s.pawn[p]]);
  return steps[me] <= steps[1 - me] ? me : 1 - me;
}

/** The passages used by one shortest path of the player. */
function route(s, player) {
  const { n, open } = s;
  const used = new Uint8Array(n * n);
  const dist = distances(s, player);
  let cell = s.pawn[player];
  while (dist[cell] > 0) {
    for (const d of DIRECTIONS) {
      const next = cell + shift(d, n);
      if (open[cell] & d && dist[next] === dist[cell] - 1) {
        used[cell] |= d;
        used[next] |= d === NORTH || d === EAST ? d << 1 : d >> 1;
        cell = next;
        break;
      }
    }
  }
  return used;
}

/** A mask over all moves: 1 where legal. */
export function legalMoves(s) {
  const { n, open, wall } = s;
  const m = n - 1;
  const mask = new Uint8Array(countMoves(n));
  if (s.winner >= 0) return mask;
  const me = s.pawn[s.current], other = s.pawn[1 - s.current];
  for (const d of DIRECTIONS) {
    if (!(open[me] & d)) continue;
    const next = me + shift(d, n);
    if (next !== other) mask[next] = 1;
    else if (open[other] & d) mask[other + shift(d, n)] = 1;
    else
      for (const side of d <= SOUTH ? [EAST, WEST] : [NORTH, SOUTH])
        if (open[other] & side) mask[other + shift(side, n)] = 1;
  }
  if (s.left[s.current] === 0) return mask;
  // A wall that leaves one route intact for each player cannot cut anyone off.
  const routes = [route(s, 0), route(s, 1)];
  for (let row = 0; row < m; row++)
    for (let col = 0; col < m; col++) {
      const anchor = row * m + col;
      if (wall[anchor]) continue;
      const cell = row * n + col;
      for (const vertical of [0, 1]) {
        const kind = 1 + vertical;
        const [gap, along] = vertical ? [m, row] : [1, col];
        if (along > 0 && wall[anchor - gap] === kind) continue;
        if (along < m - 1 && wall[anchor + gap] === kind) continue;
        const [d, second] = vertical ? [EAST, cell + n] : [NORTH, cell + 1];
        let ok = true;
        for (const p of [0, 1]) {
          if (!ok || !((routes[p][cell] | routes[p][second]) & d)) continue;
          toggleWall(s, anchor, vertical);
          ok = distances(s, p)[s.pawn[p]] >= 0;
          toggleWall(s, anchor, vertical);
        }
        if (ok) mask[n * n + vertical * m * m + anchor] = 1;
      }
    }
  return mask;
}

/** Plays a legal move in place. */
export function play(s, move) {
  const { n } = s;
  const me = s.current;
  s.ply++;
  if (move < n * n) {
    s.pawn[me] = move;
    if (Math.floor(move / n) === (me === 0 ? n - 1 : 0)) {
      s.winner = me;
      return;
    }
  } else {
    const m = n - 1;
    const index = move - n * n;
    const vertical = index >= m * m ? 1 : 0;
    const anchor = index % (m * m);
    s.wall[anchor] = 1 + vertical;
    toggleWall(s, anchor, vertical);
    s.left[me]--;
  }
  s.current = 1 - me;
}
