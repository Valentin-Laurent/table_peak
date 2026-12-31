// The Quoridor screen: tap to move, drag to aim a wall, then place it.
import { ask } from "./agents.js";
import * as q from "./quoridor.js";
import { FAILED, header, load, onTap, record, save, tally, wait } from "./ui.js";

const WALLS = { 5: 3, 7: 3, 9: 10 };
const LEVELS = [
  { name: "Easy", about: "no thinking ahead", sims: 0 },
  { name: "Medium", about: "thinks a little", sims: 32 },
  { name: "Hard", about: "thinks longest", sims: 400 },
];
const CELL = 10, GAP = 2.4, PITCH = CELL + GAP;

export function mount(root, home) {
  let options = load("quoridor-options") ?? { size: 9, level: 1, first: true };
  let game = load("quoridor"); // { size, level, me, moves }
  let s, legal;
  let ghost = null; // { anchor, vertical, turned } the wall being aimed
  let hint = null;
  let note = "";
  let thinking = false;
  let asking = false;
  let alive = true;

  const agent = () => 1 - game.me;

  function replay() {
    s = q.start(game.size, WALLS[game.size]);
    for (const move of game.moves) q.play(s, move);
    legal = q.legalMoves(s);
    ghost = hint = null;
  }

  // --- Setup

  function drawSetup() {
    const row = (name, items) =>
      `<fieldset><legend>${name}</legend><div class="row">${items
        .map(([key, value, text, about]) => `<button data-do="pick" data-key="${key}" data-value="${value}" aria-pressed="${options[key] === value}">${text}${about ? `<small>${about}</small>` : ""}</button>`)
        .join("")}</div></fieldset>`;
    root.innerHTML = `<div class="game">${header("Quoridor")}<div class="choices">
      ${row("Board", [5, 7, 9].map((n) => ["size", n, `${n} × ${n}`, `${WALLS[n]} walls each`]))}
      ${row("Agent", LEVELS.map((l, i) => ["level", i, l.name, l.about]))}
      ${row("Who starts", [["first", true, "You", ""], ["first", false, "Agent", ""]])}
      <button class="btn main" data-do="start">Play</button></div>
      <p class="say">Reach the far side first. Each turn, move one step or place a wall, but never close the last way through.</p></div>`;
  }

  // --- Board. The person always walks up the screen.

  const viewRow = (row) => (game.me === 0 ? game.size - 1 - row : row);
  const cellAt = (cell) => [(cell % game.size) * PITCH, viewRow(Math.floor(cell / game.size)) * PITCH];

  function wallRect(anchor, vertical, attrs) {
    const m = game.size - 1;
    const row = Math.floor(anchor / m), col = anchor % m;
    const y = Math.min(viewRow(row), viewRow(row + 1));
    const long = 2 * CELL + GAP;
    return vertical
      ? `<rect x="${(col + 1) * PITCH - GAP}" y="${y * PITCH}" width="${GAP}" height="${long}" rx="1" ${attrs}/>`
      : `<rect x="${col * PITCH}" y="${(y + 1) * PITCH - GAP}" width="${long}" height="${GAP}" rx="1" ${attrs}/>`;
  }

  const wallMove = ({ anchor, vertical }) => game.size ** 2 + (vertical ? (game.size - 1) ** 2 : 0) + anchor;

  function moveMark(move, attrs) {
    const n = game.size, m = n - 1;
    if (move >= n * n) return wallRect((move - n * n) % (m * m), move - n * n >= m * m, attrs);
    const [x, y] = cellAt(move);
    return `<rect x="${x + 0.6}" y="${y + 0.6}" width="${CELL - 1.2}" height="${CELL - 1.2}" rx="2" ${attrs}/>`;
  }

  function board() {
    const n = game.size;
    const side = n * PITCH - GAP;
    const out = [`<rect class="floor" x="-3" y="-3" width="${side + 6}" height="${side + 6}" rx="4"/>`];
    for (let c = 0; c < n * n; c++) {
      const [x, y] = cellAt(c);
      const end = y === 0;
      out.push(`<rect class="cell ${end ? "goal" : ""}" x="${x}" y="${y}" width="${CELL}" height="${CELL}" rx="1.6"/>`);
    }
    game.moves.forEach((move, i) => {
      if (move < n * n) return;
      const last = i === game.moves.length - 1 ? "last" : "";
      out.push(moveMark(move, `class="${i % 2 === game.me ? "me" : "them"} ${last}"`));
    });
    if (s.winner < 0 && s.current === game.me && !thinking)
      for (let c = 0; c < n * n; c++) {
        if (!legal[c]) continue;
        const [x, y] = cellAt(c);
        out.push(`<circle class="dot" cx="${x + 5}" cy="${y + 5}" r="1.7"/>`);
      }
    for (const p of [0, 1]) {
      const [x, y] = cellAt(s.pawn[p]);
      out.push(`<circle class="${p === game.me ? "me" : "them"}" cx="${x + 5}" cy="${y + 5}" r="3.6"/>`);
    }
    if (hint) out.push(moveMark(hint.move, 'class="tip"'));
    if (ghost) out.push(wallRect(ghost.anchor, ghost.vertical, `class="ghost ${legal[wallMove(ghost)] ? "" : "bad"}"`));
    return `<svg class="board" viewBox="-3 -3 ${side + 6} ${side + 6}" role="img" aria-label="Quoridor board">${out.join("")}</svg>`;
  }

  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

  function bar(p) {
    const steps = q.distances(s, p)[s.pawn[p]];
    const on = s.winner < 0 && s.current === p;
    return `<div class="bar ${on ? "on" : ""}"><i style="background:var(--${p === game.me ? "ink" : "clay"})"></i><b>${p === game.me ? "You" : "Agent"}</b><span>${plural(steps, "step")} to go</span><span>${plural(s.left[p], "wall")} left</span></div>`;
  }

  function foot() {
    if (asking) return `<p class="say">Give up this game and start a new one?</p><div class="actions"><button class="btn" data-do="stay">Keep playing</button><button class="btn main" data-do="again">New game</button></div>`;
    if (s.winner >= 0)
      return `<p class="say">${s.winner === game.me ? "You win!" : "The agent wins."} ${tally(key())}</p><div class="actions"><button class="btn" data-do="undo">Undo</button><button class="btn main" data-do="again">New game</button></div>`;
    if (ghost) {
      const ok = legal[wallMove(ghost)];
      return `<p class="say">${ok ? "Drag to adjust the wall." : "A wall can't go there."}</p><div class="actions"><button class="btn" data-do="cancel">Cancel</button><button class="btn" data-do="turn">Turn</button><button class="btn main" data-do="place" ${ok ? "" : "disabled"}>Place wall</button></div>`;
    }
    const mine = s.current === game.me;
    const text = note || (!mine || thinking ? "The agent is thinking." : s.left[game.me] ? "Tap a dot to move, or drag on the board to place a wall." : "Tap a dot to move.");
    const canUndo = mine && !thinking && game.moves.length > game.me;
    return `<p class="say" aria-live="polite">${text}</p><div class="actions"><button class="btn" data-do="undo" ${canUndo ? "" : "disabled"}>Undo</button><button class="btn" data-do="hint" ${mine && !thinking ? "" : "disabled"}>Hint</button></div>`;
  }

  const key = () => `quoridor-${game.size}-${game.level}`;

  function draw() {
    if (!alive) return;
    if (!game) return drawSetup();
    root.innerHTML = `<div class="game">${header(`Quoridor, ${LEVELS[game.level].name.toLowerCase()}`, '<button data-do="ask">New game</button>')}
      <div class="space"></div>${bar(agent())}${board()}${bar(game.me)}<div class="space"></div>${foot()}</div>`;
  }

  function act(move) {
    note = "";
    game.moves.push(move);
    // An undone and replayed ending counts once.
    replay();
    if (s.winner >= 0 && !game.counted) {
      record(key(), s.winner === game.me ? "won" : "lost");
      game.counted = true;
    }
    save("quoridor", game);
    draw();
    if (s.winner < 0 && s.current === agent()) agentTurn();
  }

  async function agentTurn() {
    const mine = game, length = game.moves.length;
    try {
      const vary = length < 6; // so that games differ
      const [{ move }] = await Promise.all([ask({ game: "quoridor", state: s, sims: LEVELS[game.level].sims, vary }), wait(500)]);
      if (alive && game === mine && game.moves.length === length) act(move);
    } catch {
      note = FAILED;
      draw();
    }
  }

  // --- Touch

  let press = null;

  function boardPoint(event) {
    const svg = root.querySelector(".board");
    const box = svg.getBoundingClientRect();
    const scale = (game.size * PITCH - GAP + 6) / box.width;
    return [(event.clientX - box.left) * scale - 3, (event.clientY - box.top) * scale - 3];
  }

  function aim([x, y]) {
    const m = game.size - 1;
    const clamp = (v) => Math.max(0, Math.min(m - 1, Math.round((v + GAP / 2) / PITCH) - 1));
    const col = clamp(x), line = clamp(y);
    const row = game.me === 0 ? m - 1 - line : line;
    const across = Math.abs(x - ((col + 1) * PITCH - GAP / 2));
    const down = Math.abs(y - ((line + 1) * PITCH - GAP / 2));
    const next = { anchor: row * m + col, vertical: ghost?.turned ? ghost.vertical : across < down, turned: ghost?.turned };
    if (!next.turned && !legal[wallMove(next)] && legal[wallMove({ ...next, vertical: !next.vertical })]) next.vertical = !next.vertical;
    if (ghost && next.anchor === ghost.anchor && next.vertical === ghost.vertical) return;
    ghost = next;
    hint = null;
    draw();
  }

  const ready = () => game && s.winner < 0 && s.current === game.me && !asking;

  function down(event) {
    if (!event.target.closest(".board") || !ready()) return;
    press = { id: event.pointerId, x: event.clientX, y: event.clientY, dragging: false };
  }

  function moved(event) {
    if (press?.id !== event.pointerId || !s.left[game.me]) return;
    if (!press.dragging && Math.hypot(event.clientX - press.x, event.clientY - press.y) < 9) return;
    press.dragging = true;
    const [x, y] = boardPoint(event);
    aim([x, y - (event.pointerType === "touch" ? CELL * 0.9 : 0)]); // above the finger
  }

  function up(event) {
    if (press?.id !== event.pointerId) return;
    const { dragging } = press;
    press = null;
    if (dragging || !ready()) return;
    const [x, y] = boardPoint(event);
    const n = game.size;
    const col = Math.floor((x + GAP / 2) / PITCH), line = Math.floor((y + GAP / 2) / PITCH);
    if (col >= 0 && col < n && line >= 0 && line < n) {
      const cell = (game.me === 0 ? n - 1 - line : line) * n + col;
      if (legal[cell]) return act(cell);
    }
    if (s.left[game.me]) aim([x, y]);
  }

  const cancelPress = () => (press = null);
  // On the document: drawing replaces the board while a finger is still on it.
  const listeners = { pointerdown: down, pointermove: moved, pointerup: up, pointercancel: cancelPress };
  for (const [name, fn] of Object.entries(listeners)) document.addEventListener(name, fn);

  const stop = onTap(root, {
    home,
    pick: (el) => {
      options = { ...options, [el.dataset.key]: JSON.parse(el.dataset.value) };
      save("quoridor-options", options);
      draw();
    },
    start: () => {
      game = { size: options.size, level: options.level, me: options.first ? 0 : 1, moves: [] };
      note = "";
      replay();
      save("quoridor", game);
      draw();
      if (s.current === agent()) agentTurn();
    },
    ask: () => { asking = s.winner < 0 && game.moves.length > 1; draw(); if (!asking) again(); },
    stay: () => { asking = false; draw(); },
    again: () => again(),
    cancel: () => { ghost = null; draw(); },
    turn: () => { ghost = { ...ghost, vertical: !ghost.vertical, turned: true }; draw(); },
    place: () => act(wallMove(ghost)),
    undo: () => {
      do game.moves.pop(); while (game.moves.length % 2 !== game.me);
      note = "";
      replay();
      save("quoridor", game);
      draw();
    },
    hint: async () => {
      const length = game.moves.length, mine = game;
      thinking = true;
      note = "Looking for a good move.";
      draw();
      try {
        const answer = await ask({ game: "quoridor", state: s, sims: LEVELS[2].sims });
        if (!alive || game !== mine || game.moves.length !== length) return;
        hint = answer;
        note = `The agent would play the dashed move. It gives you a ${Math.round(answer.chance * 100)}% chance.`;
      } catch {
        note = FAILED;
      } finally {
        thinking = false;
      }
      draw();
    },
  });

  function again() {
    game = null;
    asking = false;
    save("quoridor", null);
    draw();
  }

  if (game) replay();
  draw();
  if (game && s.winner < 0 && s.current === agent()) agentTurn();
  return () => {
    alive = false;
    stop();
    for (const [name, fn] of Object.entries(listeners)) document.removeEventListener(name, fn);
  };
}
