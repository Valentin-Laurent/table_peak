// The Skyjo screen: full games to 100 points against one to seven trained agents.
import { ask } from "./agents.js";
import * as sk from "./skyjo.js";
import { FAILED, header, load, onTap, record, save, tally, wait } from "./ui.js";

const ME = 0;
const MOST = 7; // agents

export function mount(root, home) {
  const saved = load("skyjo");
  let s = saved?.s ?? null;
  let round = saved?.round ?? 1;
  let setup = []; // slots picked for the first reveal
  let picked = null; // "take": the discard is chosen; "throw": the drawn card goes away
  let hint = null;
  let fresh = null; // [player, slot] just played, for the animation
  let note = "";
  let choosing = !s; // the number of agents, for a new game
  let latest = {}; // each player's last slot, until the person's next move
  let turn = 0; // numbers the agents' turns: a quick reply from the person ends the last one
  let alive = true;

  const many = () => s.val.length > 2;
  const agents = () => s.val.map((_, p) => p).slice(1);
  const name = (p) => (many() ? `Agent ${p}` : "The agent");
  const keep = () => save("skyjo", { s, round });
  const myTurn = () => s.current === ME && (s.phase === sk.TURN || s.phase === sk.DRAWN);

  function card(value, { small, extra = "", act = "", slot = 0, label } = {}) {
    const back = value === null;
    const kind = back ? "back" : value < 0 ? "neg" : value === 0 ? "zero" : value < 5 ? "low" : value < 9 ? "mid" : "high";
    const text = back ? "" : String(value).replace("-", "−");
    const attrs = `class="card ${kind} ${extra}" data-v="${small ? "" : text}" aria-label="${label ?? (back ? "face-down card" : text)}"`;
    return act ? `<button data-do="${act}" data-slot="${slot}" ${attrs}>${text}</button>` : `<div role="img" ${attrs}>${text}</div>`;
  }

  function grid(p) {
    const small = p !== ME;
    const cells = s.val[p].map((value, slot) => {
      const status = s.status[p][slot];
      if (status === sk.GONE) return '<div class="card gone"></div>';
      const hidden = status === sk.HIDDEN;
      let extra = "", act = "";
      if (p === ME) {
        const can = s.phase === sk.SETUP ? !setup.includes(slot)
          : myTurn() && (picked === "throw" ? hidden : picked === "take" || s.phase === sk.DRAWN);
        if (can) [extra, act] = ["can", "slot"];
        if (hint?.slot === slot) extra = "hint";
      }
      if (small && many() && latest[p] === slot) extra += " latest";
      if (fresh && fresh[0] === p && fresh[1] === slot) extra += " new";
      const shownNow = !hidden || (p === ME && setup.includes(slot));
      return card(shownNow ? value : null, { small, extra, act, slot });
    });
    return `<div class="grid ${small ? "small" : ""}">${cells.join("")}</div>`;
  }

  function bar(p) {
    const points = s.phase === sk.OVER ? "" : `showing ${sk.shown(s, p)}`;
    const on = s.phase !== sk.OVER && (s.phase === sk.SETUP ? p === ME : s.current === p);
    return `<div class="bar ${on ? "on" : ""}"><b>${p === ME ? "You" : "Agent"}</b><span>${many() && s.scores ? gained(p) : points}</span><span>${s.totals[p]} points</span></div>`;
  }

  const gained = (p) => `${s.scores[p] >= 0 ? "+" : "−"}${Math.abs(s.scores[p])}`;

  /** Several agents, in the order they play. */
  function table() {
    const columns = { 2: 2, 3: 3, 4: 2, 5: 3, 6: 3, 7: 4 }[agents().length];
    const seats = agents().map((p) => `<div class="seat ${s.phase !== sk.OVER && s.phase !== sk.SETUP && s.current === p ? "on" : ""}">
      <p><b>${name(p)}</b><span>${s.totals[p]}<i> pts</i></span></p>${grid(p)}
      <p><span>${s.scores ? gained(p) : `${s.ender === p ? "ended with" : "shows"} ${sk.shown(s, p)}`}</span></p></div>`);
    return `<div class="table ${columns > 3 ? "tight" : ""}" style="--cols:${columns};--rows:${Math.ceil(seats.length / columns)}">${seats.join("")}</div>`;
  }

  function prompt() {
    if (note) return note;
    if (s.phase === sk.SETUP) return "Turn over two of your cards.";
    if (!myTurn()) return many() ? "The agents are playing." : "The agent is thinking.";
    const last = s.ender >= 0 ? "Last turn! " : "";
    if (s.phase === sk.TURN) return picked ? `Tap the card that the ${top()} replaces.` : `${last}Draw a card, or take the ${top()}.`;
    if (picked) return "Now turn over a face-down card.";
    return `Put the ${s.card} on a card, or tap the discard pile to throw it away.`;
  }

  const top = () => s.pile[s.pile.length - 1];

  function result() {
    const over = sk.gameOver(s);
    const first = sk.leaders(s);
    const title = !over ? `Round ${round} is over.`
      : first.length > 1 ? (many() ? `${first.map((p) => (p === ME ? "You" : name(p))).join(" and ")} share the win.` : "The game is a draw.")
        : first[0] === ME ? "You win the game!" : `${name(first[0])} wins the game.`;
    const double = s.doubled ? ` ${s.ender === ME ? "Your" : `${name(s.ender)}'s`} points doubled for ending without the lowest score.` : "";
    const row = (who, p) => `<span>${who}</span><b>${gained(p)}</b><span>${s.totals[p]} points</span>`;
    const scores = many() ? "" : `<div class="scores">${row("You", ME)}${row("Agent", 1)}</div>`;
    return `<p class="say">${title}${double}</p>${scores}
      <p class="bar"><span>${over ? tally(key(), many() ? "agents" : "agent") : ""}</span></p>
      <div class="actions"><button class="btn main" data-do="${over ? "again" : "next"}">${over ? "Play again" : "Next round"}</button></div>`;
  }

  const key = () => (many() ? `skyjo-${s.val.length}` : "skyjo");

  function chooser() {
    const going = s && s.phase !== sk.OVER;
    const choices = Array.from({ length: MOST }, (_, i) => `<button class="btn" data-do="start" data-agents="${i + 1}">${i + 1}</button>`);
    return `<div class="game skyjo">${header("New Skyjo game")}<div class="space"></div>
      <p class="say">How many agents do you want to play against?</p><div class="choices">${choices.join("")}</div>
      <p class="say soft">${going ? "This ends the game you are playing." : ""}</p>
      <div class="actions">${s ? `<button class="btn main" data-do="stay">${going ? "Keep playing" : "Back"}</button>` : ""}</div><div class="space"></div></div>`;
  }

  function draw() {
    if (!alive) return;
    if (choosing) {
      root.innerHTML = chooser();
      return;
    }
    const over = s.phase === sk.OVER;
    const canDraw = myTurn() && s.phase === sk.TURN;
    const canDiscard = canDraw || (myTurn() && s.phase === sk.DRAWN);
    const drawn = s.phase === sk.DRAWN;
    const piles = `<div class="piles">
      <div>${card(null, { act: canDraw ? "deck" : "", extra: hint?.deck ? "hint" : canDraw && !picked ? "can" : "", label: "deck" })}${s.deck.length} left</div>
      <div>${card(top(), { act: canDiscard ? "discard" : "", extra: hint?.discard ? "hint" : picked ? "sel" : canDiscard ? "can" : "", label: `discard pile, ${top()}` })}discard</div>
      <div>${drawn ? card(s.card, { extra: "new" }) : '<div class="empty"></div>'}${drawn ? "drawn" : "&nbsp;"}</div></div>`;
    const foot = `<p class="say" aria-live="polite">${prompt()}</p><div class="actions"><button class="btn" data-do="hint" ${myTurn() ? "" : "disabled"}>What would the agent do?</button></div>`;
    root.innerHTML = `<div class="game skyjo ${many() ? "many" : ""}" style="--rows:${agents().length > 3 ? 2 : 1}">${header(`Skyjo, round ${round}`, '<button data-do="ask">New game</button>')}
      ${many() ? table() : bar(1) + grid(1)}<div class="space"></div>${over ? "" : piles}<div class="space"></div>
      ${grid(ME)}${bar(ME)}${over ? result() : foot}</div>`;
    fresh = null;
  }

  function finishIfOver() {
    if (sk.gameOver(s)) {
      const first = sk.leaders(s);
      record(key(), !first.includes(ME) ? "lost" : first.length > 1 ? "drawn" : "won");
    }
  }

  /** Plays a move for whoever's turn it is, and shows it. */
  function act(move) {
    const p = s.current;
    sk.play(s, move);
    picked = hint = null;
    if (p === ME) latest = {};
    if (move > 0) fresh = [p, (latest[p] = (move - 1) % sk.SLOTS)];
    if (s.phase === sk.OVER) finishIfOver();
    keep();
    draw();
  }

  /** Plays for the agents until it is the person's turn. With more of them, each is quicker. */
  async function agentsPlay() {
    const game = s, mine = ++turn;
    const pace = 1 / Math.sqrt(agents().length);
    const here = () => alive && s === game && turn === mine;
    try {
      while (here() && s.current !== ME && (s.phase === sk.TURN || s.phase === sk.DRAWN)) {
        const [{ move }] = await Promise.all([ask({ game: "skyjo", state: s }), wait(700 * pace)]);
        if (!here()) return;
        const place = move >= sk.PLACE && move < sk.FLIP;
        const who = name(s.current);
        note = move === 0 ? `${who} draws.` : s.phase === sk.TURN ? `${who} takes the ${top()}.`
          : place ? `${who} keeps the ${s.card}.` : `${who} throws the ${s.card} away.`;
        act(move);
        await wait((move === 0 ? 400 : 1100) * pace);
      }
    } catch {
      if (!here()) return;
      note = FAILED;
      draw();
      return;
    }
    if (!here()) return;
    note = "";
    draw();
  }

  const stop = onTap(root, {
    home,
    ask: () => { choosing = true; draw(); },
    stay: () => { choosing = false; draw(); },
    start: (el) => restart(Number(el.dataset.agents) + 1),
    again: () => restart(s.val.length),
    next: () => {
      s = sk.deal(s.totals, s.ender);
      round++;
      begin();
    },
    deck: () => { picked = null; act(0); },
    discard: () => {
      hint = null;
      const mode = s.phase === sk.TURN ? "take" : "throw";
      picked = picked ? null : mode;
      draw();
    },
    slot: (el) => {
      const slot = Number(el.dataset.slot);
      if (s.phase === sk.SETUP) {
        setup.push(slot);
        if (setup.length === 2) {
          const first = s.starter === null;
          sk.reveal(s, s.val.map((_, p) => (p === ME ? setup : [0, 1])));
          setup = [];
          keep();
          if (first) note = s.current === ME ? "" : `${name(s.current)} has the ${many() ? "highest" : "higher"} cards and starts.`;
          draw();
          if (s.current !== ME) agentsPlay();
        } else draw();
        return;
      }
      act((picked === "throw" ? sk.FLIP : sk.PLACE) + slot);
      if (s.phase !== sk.OVER) agentsPlay();
    },
    hint: async () => {
      const game = s, turns = s.turns, phase = s.phase;
      let move;
      try {
        ({ move } = await ask({ game: "skyjo", state: s }));
      } catch {
        note = FAILED;
        return draw();
      }
      if (!alive || s !== game || s.turns !== turns || s.phase !== phase) return;
      if (move === 0) hint = { deck: true };
      else {
        const flip = move >= sk.FLIP;
        hint = { slot: (move - 1) % sk.SLOTS, discard: flip || s.phase === sk.TURN };
        picked = null;
      }
      draw();
    },
  });

  function restart(players) {
    s = sk.deal(Array(players).fill(0));
    round = 1;
    begin();
  }

  function begin() {
    setup = [];
    picked = hint = null;
    latest = {};
    note = "";
    choosing = false;
    keep();
    draw();
  }

  draw();
  if (s && s.current !== ME && s.phase !== sk.SETUP && s.phase !== sk.OVER) agentTurn();
  return () => {
    alive = false;
    stop();
  };
}
