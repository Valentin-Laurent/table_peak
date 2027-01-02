# table_peak

Training AI agents to play tabletop games.

This project is vibe-researched and vibe-coded, mostly using Claude
Code and the [superpowers](https://github.com/obra/superpowers) plugin. It
draws on patterns from open RL / game-AI work; I've tried to follow license
rules for anything reused — please open an issue if you spot an attribution
gap.

Project goals:
 - explore strategies for the games included
 - surface balance suggestions for game designers
 - refine my agentic coding setup for greenfield projects

## Roadmap

In progress: {insert link to beads tasks here?}

**Suggest a game** — game designers and creators, please open an issue with
the rules and player count; I'd love to add more games.

## Quickstart

Requires Python ≥3.12 and [`pdm`](https://pdm-project.org/).

```sh
make sync                  # pdm install — sync deps from pdm.lock into .venv
make test                  # run the test suite
.venv/bin/uvicorn table_peak.web.app:app --reload
```

Run `make help` for the full list of dev targets.

Open <http://localhost:8000/> to play. "Skyjo against the trained agent" is a full game to 100
points against the strongest agent so far. After each round, "Review this round" shows what your
decisions cost, by simulating the alternatives. The TicTacToe training entry point is
`table_peak.training.loop.train`.

### Play on a phone

[`mobile/`](mobile/) is an installable, offline version of the three games with the agents built in.

### Train a Skyjo agent

```sh
.venv/bin/python -m table_peak.training.skyjo_ppo --run runs/skyjo/first --hours 8
```

It plays itself on the fast simulator and measures itself against hand-written bots as it goes
(`runs/skyjo/first/log.jsonl`). Ctrl-C, or a file named `STOP` in the run folder, saves and stops;
the same command resumes.

These settings win 71.5% of full games against the strongest hand-written bot after about 40
minutes on 4 cores. Resumed twice from there, with `--anneal 1.5e8` and then `3.4e8`, about 3 hours
in all: 74.5%.

```sh
.venv/bin/python -m table_peak.training.skyjo_ppo --run runs/skyjo/col --hours 0.7 \
  --width 256 --depth 2 --lr 1e-3 --anneal 7e7
```

`skyjo_critic` then trains a sharper judge of positions for a finished agent, which
`agents/skyjo_lookahead.py` uses to search one turn ahead exactly (about 2 more points).

Self-play can rule out a good move for good: that 74.5% agent never completed a column of 8s or
above, because it never saw one. `skyjo_distill` cures this in a few minutes. It shows the agent
positions with pairs on offer, and corrects the moves that its own lookahead finds clearly wrong.
Copy the result to a run folder as `last.pt` to train it further (`--plant` keeps showing a few
such positions). Two rounds of this made an 82.1% agent. A third, with `--gifts`, let the network
see which cards the opponent waits for. That is the agent in the web app: 83.4%, and 59.6% of games
against the one before.

```sh
.venv/bin/python -m table_peak.training.skyjo_distill --agent runs/skyjo/col/last.pt \
  --out runs/skyjo/taught.pt --plant 0.6 --blatant 0.15 --keep 0 --lr 1e-3 --updates 4 --hours 0.1
```

To put a trained agent in the web app, export its checkpoint:

```sh
.venv/bin/python -c "from table_peak.agents.skyjo_neural import export; export('runs/skyjo/col/last.pt')"
```

For three to eight players, `skyjo_many` starts from a two-player agent and learns to watch the
whole table. In 2 hours on 3 cores it wins 52% of games against three of the strongest hand-written
bots, where a fair share is 25%. It is not in the web app yet.

```sh
.venv/bin/python -m table_peak.training.skyjo_many --run runs/skyjo/many \
  --start runs/skyjo/col/last.pt --hours 2 --lr 7e-4 --anneal 1.3e8
```

### See how the Skyjo agent wins

```sh
.venv/bin/python -m table_peak.analysis.skyjo_habits --out runs/skyjo/habits
```

It records the agent's decisions in a player's terms, then plays it against copies of itself that
may not use one habit, to see what each habit is worth. The `POCKET` bot in
`agents/skyjo_bots.py` plays six rules a person can remember, and `POCKET_MANY` adapts them to
three players or more.

## Development

Tooling: `pdm`, `ruff`, `mypy --strict`, `pytest`, `pre-commit` — config in
[`pyproject.toml`](pyproject.toml) and
[`.pre-commit-config.yaml`](.pre-commit-config.yaml). Work follows the
[beads-superpowers](https://github.com/obra/superpowers) workflow
(brainstorm → spec → plan → implement) under
[`docs/superpowers/`](docs/superpowers/), with task tracking in
[beads](https://github.com/gastownhall/beads) (`bd`).

## License

MIT — see [`LICENSE`](LICENSE). The `Game` / `State` shape is conceptually
modelled on [open_spiel](https://github.com/google-deepmind/open_spiel)
(noted in `src/table_peak/games/base.py`). Open an issue for any attribution
gap.
