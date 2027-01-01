// The trained Skyjo agent: a port of ColumnNet (training/skyjo_ppo.py) and of the encoder that
// feeds it (training/skyjo_env.py). It uses hidden cards only as counts of unseen cards, which
// both players can work out.

import { DRAWN, FLIP, GONE, HIDDEN, PLACE, SLOTS, TARGET, TURN } from "./skyjo.js";

const CONTENTS = 969; // distinct columns, once sorted
const TOKEN = 64, WIDTH = 256, CARDS = 15, REST = 59;
const FORCE_AFTER = 200; // turns after which the agent must turn cards up

/** Sorts a grid as in training. kinds: 0 cleared, 1 face down, else card + 4. */
function canonical(s, p) {
  const kind = (i) => (s.status[p][i] === GONE ? 0 : s.status[p][i] === HIDDEN ? 1 : s.val[p][i] + 4);
  const columns = [0, 1, 2, 3].map((c) => {
    const slots = [c, c + 4, c + 8].sort((a, b) => kind(b) - kind(a) || a - b);
    const kinds = slots.map(kind);
    return { slots, kinds, key: (kinds[0] * 20 + kinds[1]) * 20 + kinds[2] };
  });
  columns.sort((a, b) => b.key - a.key); // stable, like the original
  return {
    order: columns.flatMap((c) => c.slots),
    kinds: columns.flatMap((c) => c.kinds),
    contents: columns.map(({ kinds: [a, b, c] }) => (a * (a + 1) * (a + 2)) / 6 + (b * (b + 1)) / 2 + c),
  };
}

export function encode(s) {
  const me = s.current;
  const grids = [canonical(s, me), canonical(s, 1 - me)];
  const counts = new Array(CARDS).fill(0);
  for (const v of s.deck) counts[v + 2]++;
  for (const p of [0, 1]) s.val[p].forEach((v, i) => s.status[p][i] === HIDDEN && counts[v + 2]++);
  const unseen = counts.reduce((a, b) => a + b, 0);
  const mean = counts.reduce((sum, n, k) => sum + n * (k - 2), 0) / unseen;

  const rest = new Float32Array(REST);
  const turn = s.phase === TURN;
  const top = s.pile[s.pile.length - 1];
  rest[top + 2] = 1;
  if (!turn) rest[CARDS + s.card + 2] = 1;
  counts.forEach((n, k) => (rest[2 * CARDS + k] = n / 10));
  rest[45] = turn ? 1 : 0;
  rest[46] = turn ? 0 : 1;
  const extra = 47;
  grids.forEach(({ kinds }, who) => {
    const hidden = kinds.filter((k) => k === 1).length;
    const seen = kinds.reduce((sum, k) => sum + (k >= 2 ? k - 4 : 0), 0);
    rest[extra + 3 * who] = hidden / 12;
    rest[extra + 3 * who + 1] = (seen + hidden * mean) / 40;
    rest[extra + 3 * who + 2] = s.totals[who ? 1 - me : me] / TARGET;
  });
  rest[extra + 6] = s.ender >= 0 ? 1 : 0;
  rest[extra + 7] = s.deck.length / 125;
  rest[extra + 8] = mean / 6;
  rest[extra + 9] = rest[extra + 1] - rest[extra + 4];
  rest[extra + 10] = rest[extra + 2] - rest[extra + 5];
  rest[extra + 11] = s.turns / 50;

  const { kinds, order } = grids[0];
  const forced = s.turns > FORCE_AFTER;
  const mask = new Array(25).fill(false);
  mask[0] = turn && !forced;
  for (let i = 0; i < SLOTS; i++) {
    if (kinds[i] === 0 || (i % 3 > 0 && kinds[i] === kinds[i - 1])) continue;
    mask[PLACE + i] = !forced || kinds[i] === 1;
    mask[FLIP + i] = !turn && kinds[i] === 1;
  }
  if (!mask.includes(true)) mask[PLACE] = true;
  // The cards (as kinds) that would complete one of the opponent's columns.
  const wanted = new Set();
  for (let c = 0; c < SLOTS; c += 3) {
    const [x, y, z] = grids[1].kinds.slice(c, c + 3);
    if (x === y && x >= 2 && z > 0 && z < x) wanted.add(x);
    else if (y === z && y >= 2 && x > y) wanted.add(y);
  }
  const card = turn ? top : s.card;
  return { contents: grids.map((g) => g.contents), rest, mask, order, card, kinds, wanted };
}

export class SkyjoAgent {
  constructor({ header, values }) {
    this.t = {};
    let at = 0;
    for (const [name, shape] of Object.entries(header.tensors)) {
      const size = shape.reduce((a, b) => a * b, 1);
      this.t[name] = values.subarray(at, (at += size));
    }
  }

  /** Weights as PyTorch stores them, [out][in]. */
  linear(name, x) {
    const w = this.t[`${name}.weight`], b = this.t[`${name}.bias`];
    const out = new Float32Array(b.length);
    for (let o = 0; o < b.length; o++) {
      let sum = b[o];
      for (let i = 0, k = o * x.length; i < x.length; i++) sum += w[k + i] * x[i];
      out[o] = sum;
    }
    return out;
  }

  norm(name, x) {
    const w = this.t[`${name}.weight`], b = this.t[`${name}.bias`];
    const mean = x.reduce((a, v) => a + v, 0) / x.length;
    const variance = x.reduce((a, v) => a + (v - mean) ** 2, 0) / x.length;
    const scale = 1 / Math.sqrt(variance + 1e-5);
    return x.map((v, i) => (v - mean) * scale * w[i] + b[i]);
  }

  /** The best move for the player whose turn it is, and the network's value for them. */
  think(s) {
    const { contents, rest, mask, order, card, kinds, wanted } = encode(s);
    const input = new Float32Array(2 * TOKEN + REST);
    const mine = [];
    contents.forEach((four, who) =>
      four.forEach((content) => {
        const row = content + who * CONTENTS;
        const a = row * TOKEN, b = (row * CARDS + card + 2) * TOKEN;
        const token = new Float32Array(TOKEN);
        for (let i = 0; i < TOKEN; i++) {
          token[i] = this.t["alone.weight"][a + i] + this.t["paired.weight"][b + i];
          input[who * TOKEN + i] += token[i];
        }
        if (!who) mine.push(token);
      }),
    );
    input.set(rest, 2 * TOKEN);
    let h = input;
    for (const [dense, norm] of [["body.0", "body.1"], ["body.3", "body.4"]]) {
      h = this.norm(norm, this.linear(dense, h)).map(relu);
    }
    const joined = this.linear("join", h);
    const logits = new Float32Array(25);
    logits[0] = this.linear("draw", h)[0];
    mine.forEach((token, c) => {
      const x = this.linear("move.0", token.map((v, i) => relu(v + joined[i]))).map(relu);
      const six = this.linear("move.2", x);
      for (let r = 0; r < 3; r++) {
        logits[PLACE + 3 * c + r] = six[r];
        logits[FLIP + 3 * c + r] = six[3 + r];
      }
    });
    // Leaving a card that the opponent waits for has a learned price.
    const price = this.linear("price", h), priceOf = this.t["price_of.weight"];
    for (let i = 0; i < SLOTS; i++) {
      if (wanted.has(kinds[i])) logits[PLACE + i] += price[0] + priceOf[2 * (kinds[i] - 2)];
      if (wanted.has(card + 4)) logits[FLIP + i] += price[1] + priceOf[2 * (card + 2) + 1];
    }
    let best = -1;
    for (let a = 0; a < 25; a++) if (mask[a] && (best < 0 || logits[a] > logits[best])) best = a;
    const base = best >= FLIP ? FLIP : PLACE;
    return { move: best === 0 ? 0 : base + order[best - base], value: this.linear("value", h)[0] };
  }
}

const relu = (v) => (v > 0 ? v : 0);
