// Skyjo rules for two to eight players: a port of src/table_peak/games/skyjo/fast.py, which is itself
// checked against the reference engine. tests/skyjo.test.mjs replays its games here.
//
// Moves: 0 draws from the deck; 1 + slot puts the card in play in a slot (the discard, or the
// card just drawn); 13 + slot throws the drawn card away and flips a slot.

export const SLOTS = 12;
export const PLACE = 1;
export const FLIP = 13;
export const TARGET = 100;
export const HIDDEN = 0, UP = 1, GONE = 2;
export const SETUP = "setup", TURN = "turn", DRAWN = "drawn", OVER = "over";

export function shuffle(cards) {
  for (let i = cards.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [cards[i], cards[j]] = [cards[j], cards[i]];
  }
  return cards;
}

function fullDeck() {
  const deck = [];
  for (let v = -2; v <= 12; v++) {
    const copies = v === -2 ? 5 : v === 0 ? 15 : 10;
    for (let i = 0; i < copies; i++) deck.push(v);
  }
  return deck;
}

/** Deals a round, for as many players as totals. `starter` is null in the first one: the
 * highest reveal decides. */
export function deal(totals = [0, 0], starter = null) {
  const deck = shuffle(fullDeck());
  const val = totals.map(() => deck.splice(-SLOTS));
  return {
    val,
    status: totals.map(() => Array(SLOTS).fill(HIDDEN)),
    deck,
    pile: [deck.pop()],
    totals: [...totals],
    scores: null,
    current: starter ?? 0,
    starter,
    phase: SETUP,
    card: null,
    ender: -1,
    turns: 0,
  };
}

/** Every player reveals two cards (picks[player] = slots), then the round begins. */
export function reveal(s, picks) {
  const sums = picks.map((slots, p) => {
    for (const i of slots) s.status[p][i] = UP;
    return slots.reduce((sum, i) => sum + s.val[p][i], 0);
  });
  if (s.starter === null) {
    const highest = (players) => {
      const most = Math.max(...players.map((p) => sums[p]));
      return players.filter((p) => sums[p] === most);
    };
    let first = highest([...sums.keys()]);
    while (first.length > 1) {
      for (const p of first) {
        sums[p] = draw(s);
        s.pile.push(sums[p]);
      }
      first = highest(first);
    }
    s.current = first[0];
  }
  s.phase = TURN;
}

function draw(s) {
  if (s.deck.length === 0) {
    const top = s.pile.pop();
    s.deck = shuffle(s.pile);
    s.pile = [top];
  }
  return s.deck.pop();
}

export function isLegal(s, move) {
  const status = s.status[s.current];
  if (move === 0) return s.phase === TURN;
  if (s.phase !== TURN && s.phase !== DRAWN) return false;
  if (move < FLIP) return status[move - PLACE] !== GONE;
  return s.phase === DRAWN && status[move - FLIP] === HIDDEN;
}

/** Plays a legal move in place. Returns the columns it cleared. */
export function play(s, move) {
  const p = s.current;
  if (move === 0) {
    s.card = draw(s);
    s.phase = DRAWN;
    return [];
  }
  if (move >= FLIP) {
    s.pile.push(s.card);
    s.status[p][move - FLIP] = UP;
  } else {
    const slot = move - PLACE;
    const card = s.phase === TURN ? s.pile.pop() : s.card;
    s.pile.push(s.val[p][slot]);
    s.val[p][slot] = card;
    s.status[p][slot] = UP;
  }
  const cleared = clearColumns(s, p, true);
  s.card = null;
  s.turns++;
  if (s.ender < 0 && !s.status[p].includes(HIDDEN)) s.ender = p;
  s.current = (p + 1) % s.val.length;
  s.phase = TURN;
  if (s.ender === s.current) finish(s);
  return cleared;
}

function clearColumns(s, p, toPile) {
  const cleared = [];
  for (let c = 0; c < 4; c++) {
    const slots = [c, c + 4, c + 8];
    const first = s.val[p][c];
    if (!slots.every((i) => s.status[p][i] === UP && s.val[p][i] === first)) continue;
    cleared.push(c);
    for (const i of slots) {
      s.status[p][i] = GONE;
      if (toPile) s.pile.push(first);
    }
  }
  return cleared;
}

/** The face-up cards' sum. */
export function shown(s, p) {
  return s.val[p].reduce((sum, v, i) => sum + (s.status[p][i] === UP ? v : 0), 0);
}

function finish(s) {
  for (const p of s.val.keys()) {
    s.status[p] = s.status[p].map((k) => (k === HIDDEN ? UP : k));
    clearColumns(s, p, false);
  }
  s.scores = s.val.map((_, p) => shown(s, p));
  const mine = s.scores[s.ender];
  const beaten = s.scores.some((score, p) => p !== s.ender && score <= mine);
  s.doubled = beaten && mine > 0;
  if (beaten) s.scores[s.ender] = Math.max(2 * mine, 0);
  s.totals = s.totals.map((t, p) => t + s.scores[p]);
  s.phase = OVER;
}

/** The players with the lowest total. */
export const leaders = (s) => [...s.totals.keys()].filter((p) => s.totals[p] === Math.min(...s.totals));

export const gameOver = (s) => s.phase === OVER && Math.max(...s.totals) >= TARGET;
