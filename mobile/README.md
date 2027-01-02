# Table Peak on a phone

An installable web app: Skyjo, Quoridor and TicTacToe against the trained agents. Everything runs
on the phone, so it plays offline. No build step and no dependencies.

- `js/skyjo.js`, `js/quoridor.js`: rules, ported from the fast Python simulators. Skyjo seats two
  to eight players.
- `js/skyjo-agent.js`, `js/quoridor-agent.js`: the agents. The Quoridor network runs in
  WebAssembly (`net/quoridor_net.c`, rebuilt with `./build.sh`).
- `weights/`: the networks, in half precision, written by `export.py`.
- `tests/`: replays Python games and compares rules, networks and search. Run `npm test`.
- `sw.js`: offline copy. Run `node stamp.mjs` after any change, or phones keep the old version.

Try it with `python3 -m http.server` and open <http://localhost:8000/>.

To put a newly trained agent in the app, run from the repository's root:

```sh
.venv/bin/python mobile/export.py --quoridor 9:path/to/checkpoint.pt   # or --skyjo, or --skyjo-many path/to/many.pt
node mobile/stamp.mjs && (cd mobile && npm test)
```

`--skyjo` takes the two-player agent of the Python web app (`src/table_peak/agents/weights`);
`--skyjo-many` takes the agent for three to eight players from `table_peak.training.skyjo_many`.
The font is Fredoka, under the SIL Open Font License (`fonts/LICENSE`).
