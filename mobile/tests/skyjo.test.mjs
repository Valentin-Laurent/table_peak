// Replays games of the Python simulator and compares every choice of the agent.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { SkyjoAgent } from "../js/skyjo-agent.js";
import * as sk from "../js/skyjo.js";
import { parseWeights } from "../js/weights.js";

const here = (path) => new URL(path, import.meta.url);
const rounds = JSON.parse(readFileSync(here("skyjo.json")));
const file = readFileSync(here("../weights/skyjo.bin"));
const agent = new SkyjoAgent(parseWeights(file.buffer.slice(file.byteOffset, file.byteOffset + file.length)));

test("rules and agent match the Python simulator", () => {
  let same = 0, all = 0;
  for (const r of rounds) {
    const s = { ...sk.deal(r.totals, r.current), val: r.val, status: r.status, deck: r.deck, pile: r.pile, phase: sk.TURN };
    r.moves.forEach((move, i) => {
      const { move: choice, value } = agent.think(s);
      all++;
      same += choice === r.choices[i][0];
      assert.ok(Math.abs(value - r.choices[i][1]) < 0.01, `value ${value}, not ${r.choices[i][1]}`);
      assert.ok(sk.isLegal(s, move));
      sk.play(s, move);
    });
    assert.equal(s.phase === sk.OVER, r.over);
    assert.deepEqual(s.status, r.end_status);
    assert.deepEqual(s.pile, r.end_pile);
    if (r.over) assert.deepEqual(s.scores, r.scores);
  }
  assert.ok(rounds.filter((r) => r.over).length > 20);
  assert.ok(same / all > 0.995, `${same} of ${all} choices agree`);
});

test("whole games against itself end, with all 150 cards accounted for", () => {
  for (let g = 0; g < 20; g++) {
    let s = sk.deal();
    for (;;) {
      sk.reveal(s, [0, 5], [0, 1]);
      while (s.phase !== sk.OVER) {
        sk.play(s, agent.think(s).move);
        if (s.phase === sk.OVER) break;
        const held = [0, 1].flatMap((p) => s.status[p]).filter((k) => k !== sk.GONE).length;
        assert.equal(held + s.deck.length + s.pile.length + (s.card === null ? 0 : 1), 150);
      }
      if (sk.gameOver(s)) break;
      s = sk.deal(s.totals, s.ender);
    }
  }
});
