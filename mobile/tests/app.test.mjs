import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { bestMoves } from "../js/tictactoe.js";
import { stamped } from "../stamp.mjs";

test("sw.js lists the current files (run: node stamp.mjs)", () => {
  assert.equal(readFileSync(new URL("../sw.js", import.meta.url), "utf8"), stamped());
});

test("the TicTacToe agent never loses", () => {
  const wins = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];
  const won = (b, p) => wins.some((l) => l.every((i) => b[i] === p));
  const explore = (b, agentMoves) => {
    assert.ok(!won(b, 1));
    if (won(b, 2) || !b.includes(0)) return;
    const moves = agentMoves ? bestMoves(b, 2) : b.flatMap((v, i) => (v ? [] : [i]));
    for (const i of moves) explore(b.with(i, agentMoves ? 2 : 1), !agentMoves);
  };
  explore(Array(9).fill(0), false);
  explore(Array(9).fill(0), true);
});
