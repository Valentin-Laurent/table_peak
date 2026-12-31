// The trained Quoridor agent: a port of agents/quoridor_search.py for one game at a time. The
// network itself runs in net/quoridor_net.wasm.

import { copy, countMoves, distances, leader, legalMoves, play } from "./quoridor.js";

const PLANES = 8;
const VISIT_BONUS = 50;
const CONSIDERED = 16;

export class QuoridorNet {
  constructor(wasm, { header, values }) {
    this.wasm = wasm.exports;
    this.size = header.size;
    this.walls = header.walls;
    this.blocks = header.blocks;
    this.cap = header.cap;
    this.moves = countMoves(this.size);
    new Float32Array(this.wasm.memory.buffer, this.wasm.weights_at(), values.length).set(values);
    this.input = new Float32Array(this.wasm.memory.buffer, this.wasm.input_at(), this.size ** 2 * PLANES);
    this.output = new Float32Array(this.wasm.memory.buffer, this.wasm.output_at(), this.moves + 1);
  }

  /** Policy logits and value for the player to move, who always walks up the board. */
  evaluate(s) {
    const { n } = s;
    const m = n - 1;
    const me = s.current;
    const turned = me === 1;
    const x = this.input.fill(0);
    const at = (cell) => (turned ? (m - Math.floor(cell / n)) * n + (cell % n) : cell);
    for (const k of [0, 1]) {
      const player = k === 0 ? me : 1 - me;
      x[at(s.pawn[player]) * PLANES + k] = 1;
      const dist = distances(s, player);
      for (let c = 0; c < n * n; c++) {
        x[c * PLANES + 4 + k] = s.left[player] * 0.2;
        x[at(c) * PLANES + 6 + k] = dist[c] / (2 * n);
      }
    }
    s.wall.forEach((kind, anchor) => {
      if (!kind) return;
      const row = Math.floor(anchor / m);
      x[((turned ? m - 1 - row : row) * n + (anchor % m)) * PLANES + 1 + kind] = 1;
    });
    this.wasm.forward(n, this.blocks);
    const logits = new Float32Array(this.moves);
    for (let a = 0; a < this.moves; a++) logits[a] = this.output[turned ? turnMove(a, n) : a];
    return { logits, value: Math.tanh(this.output[this.moves]) };
  }
}

/** The same move seen from the other side of the board. */
function turnMove(a, n) {
  if (a < n * n) return (n - 1 - Math.floor(a / n)) * n + (a % n);
  const m = n - 1;
  const index = a - n * n;
  const base = index >= m * m ? m * m : 0;
  const anchor = index - base;
  return n * n + base + (m - 1 - Math.floor(anchor / m)) * m + (anchor % m);
}

/** Policy logits corrected by the search's values (completed Q-values). */
function improvedLogits({ logits, legal, value, visits, totals }) {
  let top = -Infinity, count = 0, most = 0;
  for (let a = 0; a < logits.length; a++) {
    if (legal[a] && logits[a] > top) top = logits[a];
    count += visits[a];
    if (visits[a] > most) most = visits[a];
  }
  let weight = 0, mixed = 0;
  for (let a = 0; a < logits.length; a++)
    if (visits[a]) {
      const p = Math.exp(logits[a] - top);
      weight += p;
      mixed += (p * totals[a]) / visits[a];
    }
  const untried = count ? (value + (count * mixed) / weight) / (1 + count) : value;
  const scale = VISIT_BONUS + most;
  const out = new Float64Array(logits.length).fill(-Infinity);
  for (let a = 0; a < logits.length; a++)
    if (legal[a]) out[a] = logits[a] - top + scale * 0.5 * (visits[a] ? totals[a] / visits[a] : untried);
  return out;
}

/** How often a move must have been tried to be eligible, at each simulation. */
export function visitSchedule(sims) {
  const out = [];
  const rounds = Math.ceil(Math.log2(CONSIDERED));
  let visits = 0, width = CONSIDERED;
  while (out.length < sims) {
    const repeats = Math.max(1, Math.floor(sims / (rounds * width)));
    for (let k = 0; k < repeats; k++, visits++) for (let i = 0; i < width; i++) out.push(visits);
    width = Math.max(2, width >> 1);
  }
  return out.slice(0, sims);
}

function pickRoot(node, noise, wanted) {
  const improved = improvedLogits(node);
  let best = -1, fallback = -1;
  for (let a = 0; a < improved.length; a++) {
    if (!node.legal[a]) continue;
    improved[a] += noise[a];
    if (fallback < 0 || improved[a] > improved[fallback]) fallback = a;
    if (node.visits[a] === wanted && (best < 0 || improved[a] > improved[best])) best = a;
  }
  return best < 0 ? fallback : best;
}

function pickInner(node) {
  const improved = improvedLogits(node);
  let top = -Infinity, sum = 0, count = 0;
  for (const v of improved) if (v > top) top = v;
  for (let a = 0; a < improved.length; a++) {
    improved[a] = Math.exp(improved[a] - top);
    sum += improved[a];
    count += node.visits[a];
  }
  let best = -1, bestScore = -Infinity;
  for (let a = 0; a < improved.length; a++) {
    if (!node.legal[a]) continue;
    const score = improved[a] / sum - node.visits[a] / (1 + count);
    if (score > bestScore) [best, bestScore] = [a, score];
  }
  return best;
}

function makeNode(net, s, cap) {
  if (s.winner >= 0) return { s, done: true, value: -1 }; // for the player who was to move next
  if (s.ply >= cap) return { s, done: true, value: leader(s) === s.current ? 1 : -1 };
  const moves = countMoves(s.n);
  return {
    s,
    done: false,
    ...net.evaluate(s),
    legal: legalMoves(s),
    visits: new Int32Array(moves),
    totals: new Float64Array(moves),
    kids: new Array(moves),
  };
}

/** Best move and chance of winning for the player to move. `vary` adds some variety. */
export function search(net, position, sims, { vary = false } = {}) {
  // Games longer than in training go on; the search then looks a little further ahead.
  const cap = Math.max(net.cap, position.ply + 40);
  const root = makeNode(net, position, cap);
  const noise = root.logits.map(() => (vary ? -Math.log(-Math.log(Math.random() || 0.5)) : 0));
  for (const wanted of visitSchedule(sims)) {
    const path = [];
    let node = root;
    while (!node.done) {
      const a = node === root ? pickRoot(node, noise, wanted) : pickInner(node);
      path.push([node, a]);
      if (node.kids[a]) {
        node = node.kids[a];
        continue;
      }
      const s = copy(node.s);
      play(s, a);
      node = node.kids[a] = makeNode(net, s, cap);
      break;
    }
    let v = node.value;
    for (const [parent, a] of path.reverse()) {
      v = -v;
      parent.visits[a]++;
      parent.totals[a] += v;
    }
  }
  const improved = improvedLogits(root);
  const most = Math.max(...root.visits);
  let move = -1;
  for (let a = 0; a < improved.length; a++) {
    if (!root.legal[a] || root.visits[a] !== most) continue;
    if (move < 0 || improved[a] + noise[a] > improved[move] + noise[move]) move = a;
  }
  const spent = root.visits.reduce((a, b) => a + b, 0);
  const value = (root.value + root.totals.reduce((a, b) => a + b, 0)) / (1 + spent);
  return { move, chance: (value + 1) / 2 };
}
