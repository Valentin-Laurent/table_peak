// Replays games of the Python simulator and compares legal moves, network and search.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { QuoridorNet, search } from "../js/quoridor-agent.js";
import * as q from "../js/quoridor.js";
import { parseWeights } from "../js/weights.js";

const read = (path) => {
  const file = readFileSync(new URL(path, import.meta.url));
  return file.buffer.slice(file.byteOffset, file.byteOffset + file.length);
};

for (const size of [5, 7, 9]) {
  test(`${size}x${size} matches the Python simulator, network and search`, async () => {
    const { instance } = await WebAssembly.instantiate(read("../net/quoridor_net.wasm"));
    const net = new QuoridorNet(instance, parseWeights(read(`../weights/quoridor${size}.bin`)));
    const games = JSON.parse(new TextDecoder().decode(read(`quoridor${size}.json`)));
    let all = 0, raw = 0, searched = 0;
    for (const game of games) {
      const s = q.start(size, net.walls);
      for (const [move, count, sum, rawMove, value, searchMove] of game.plies) {
        const legal = [...q.legalMoves(s).entries()].filter(([, ok]) => ok).map(([a]) => a);
        assert.equal(legal.length, count);
        assert.equal(legal.reduce((a, b) => a + b, 0), sum);
        assert.ok(Math.abs(net.evaluate(s).value - value) < 0.02);
        all++;
        raw += search(net, s, 0).move === rawMove;
        if (all % 4 === 0) searched += search(net, s, 32).move === searchMove;
        q.play(s, move);
      }
      assert.equal(s.winner, game.winner);
    }
    // Near-equal moves can swap: the app keeps weights in half precision.
    console.log(`${size}x${size}: raw ${raw}/${all}, search ${searched}/${all >> 2}`);
    assert.ok(raw / all > 0.98 && searched / (all >> 2) > 0.95, `raw ${raw}, search ${searched} of ${all}`);
    const before = performance.now();
    search(net, q.start(size, net.walls), 200);
    console.log(`  200 simulations: ${Math.round(performance.now() - before)} ms`);
  });
}
