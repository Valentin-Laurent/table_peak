// The Skyjo screen: full games to 100 points against the trained agent.
import { ask } from "./agents.js";
import * as sk from "./skyjo.js";
import { FAILED, header, load, onTap, record, save, tally, wait } from "./ui.js";

const ME = 0, AGENT = 1;

export function mount(root, home) {
  const saved = load("skyjo");
  let s = saved?.s ?? sk.deal();
  let round = saved?.round ?? 1;
  let setup = []; // slots picked for the first reveal
  let picked = null; // "take": the discard is chosen; "throw": the drawn card goes away
  let hint = null;
  let fresh = null; // [player, slot] just played, for the animation
  let note = "";
  let asking = false; // whether to give up this game
  let turn = 0; // numbers the agent's turns: a quick reply from the person ends the last one
  let alive = true;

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
    const small = p === AGENT;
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
      if (fresh && fresh[0] === p && fresh[1] === slot) extra += " new";
      const shownNow = !hidden || (p === ME && setup.includes(slot));
      return card(shownNow ? value : null, { small, extra, act, slot });
    });
    return `<div class="grid ${small ? "small" : ""}">${cells.join("")}</div>`;
  }

  function bar(p) {
    const points = s.phase === sk.OVER ? "" : `showing ${sk.shown(s, p)}`;
    const on = s.phase !== sk.OVER && (s.phase === sk.SETUP ? p === ME : s.current === p);
    return `<div class="bar ${on ? "on" : ""}"><b>${p === ME ? "You" : "Agent"}</b><span>${points}</span><span>${s.totals[p]} points</span></div>`;
  }

  function prompt() {
    if (note) return note;
    if (s.phase === sk.SETUP) return "Turn over two of your cards.";
    if (!myTurn()) return "The agent is thinking.";
    const last = s.ender === AGENT ? "Last turn! " : "";
    if (s.phase === sk.TURN) return picked ? `Tap the card that the ${top()} replaces.` : `${last}Draw a card, or take the ${top()}.`;
    if (picked) return "Now turn over a face-down card.";
    return `Put the ${s.card} on a card, or tap the discard pile to throw it away.`;
  }

  const top = () => s.pile[s.pile.length - 1];

  function result() {
    const over = sk.gameOver(s);
    const [mine, theirs] = s.totals;
    const title = !over ? `Round ${round} is over.`
      : mine < theirs ? "You win the game!" : mine > theirs ? "The agent wins the game." : "The game is a draw.";
    const double = s.doubled ? ` ${s.ender === ME ? "Your" : "The agent's"} points doubled for ending without the lowest score.` : "";
    const row = (name, p) => `<span>${name}</span><b>${s.scores[p] >= 0 ? "+" : "−"}${Math.abs(s.scores[p])}</b><span>${s.totals[p]} points</span>`;
    return `<p class="say">${title}${double}</p><div class="scores">${row("You", ME)}${row("Agent", AGENT)}</div>
      <p class="bar"><span>${over ? tally("skyjo") : ""}</span></p>
      <div class="actions"><button class="btn main" data-do="${over ? "restart" : "next"}">${over ? "New game" : "Next round"}</button></div>`;
  }

  function draw() {
    if (!alive) return;
    const over = s.phase === sk.OVER;
    const canDraw = myTurn() && s.phase === sk.TURN;
    const canDiscard = canDraw || (myTurn() && s.phase === sk.DRAWN);
    const drawn = s.phase === sk.DRAWN;
    const piles = `<div class="piles">
      <div>${card(null, { act: canDraw ? "deck" : "", extra: hint?.deck ? "hint" : canDraw && !picked ? "can" : "", label: "deck" })}${s.deck.length} left</div>
      <div>${card(top(), { act: canDiscard ? "discard" : "", extra: hint?.discard ? "hint" : picked ? "sel" : canDiscard ? "can" : "", label: `discard pile, ${top()}` })}discard</div>
      <div>${drawn ? card(s.card, { extra: "new" }) : '<div class="empty"></div>'}${drawn ? "drawn" : "&nbsp;"}</div></div>`;
    const foot = asking
      ? `<p class="say">Give up this game and start a new one?</p><div class="actions"><button class="btn" data-do="stay">Keep playing</button><button class="btn main" data-do="restart">New game</button></div>`
      : `<p class="say" aria-live="polite">${prompt()}</p><div class="actions"><button class="btn" data-do="hint" ${myTurn() ? "" : "disabled"}>What would the agent do?</button></div>`;
    root.innerHTML = `<div class="game skyjo">${header(`Skyjo, round ${round}`, '<button data-do="ask">New game</button>')}
      ${bar(AGENT)}${grid(AGENT)}<div class="space"></div>${over ? "" : piles}<div class="space"></div>
      ${grid(ME)}${bar(ME)}${over ? result() : foot}</div>`;
    fresh = null;
  }

  function finishIfOver() {
    if (sk.gameOver(s)) {
      const [mine, theirs] = s.totals;
      record("skyjo", mine < theirs ? "won" : mine > theirs ? "lost" : "drawn");
    }
  }

  /** Plays a move for whoever's turn it is, and shows it. */
  function act(move) {
    const p = s.current;
    sk.play(s, move);
    picked = hint = null;
    if (move > 0) fresh = [p, (move - 1) % sk.SLOTS];
    if (s.phase === sk.OVER) finishIfOver();
    keep();
    draw();
  }

  async function agentTurn() {
    const game = s, mine = ++turn;
    const here = () => alive && s === game && turn === mine;
    try {
      while (here() && s.current === AGENT && (s.phase === sk.TURN || s.phase === sk.DRAWN)) {
        const [{ move }] = await Promise.all([ask({ game: "skyjo", state: s }), wait(700)]);
        if (!here()) return;
        const place = move >= sk.PLACE && move < sk.FLIP;
        note = move === 0 ? "The agent draws." : s.phase === sk.TURN ? `The agent takes the ${top()}.`
          : place ? `The agent keeps the ${s.card}.` : `The agent throws the ${s.card} away.`;
        act(move);
        await wait(move === 0 ? 400 : 1100);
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
    ask: () => { asking = s.phase !== sk.OVER; asking ? draw() : handlers.restart(); },
    stay: () => { asking = false; draw(); },
    restart: () => handlers.restart(),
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
          sk.reveal(s, setup, [0, 1]);
          setup = [];
          keep();
          if (first) note = s.current === ME ? "" : "The agent has the higher cards and starts.";
          draw();
          if (s.current === AGENT) agentTurn();
        } else draw();
        return;
      }
      act((picked === "throw" ? sk.FLIP : sk.PLACE) + slot);
      if (s.phase !== sk.OVER) agentTurn();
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

  const handlers = {
    restart: () => {
      s = sk.deal();
      round = 1;
      begin();
    },
  };

  function begin() {
    setup = [];
    picked = hint = null;
    note = "";
    asking = false;
    keep();
    draw();
  }

  draw();
  if (s.current === AGENT && s.phase !== sk.SETUP && s.phase !== sk.OVER) agentTurn();
  return () => {
    alive = false;
    stop();
  };
}
