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
minutes on 4 cores. The agent in the web app was resumed twice from there, with `--anneal 1.5e8`
and then `3.4e8`, about 3 hours in all: 74.5%.

```sh
.venv/bin/python -m table_peak.training.skyjo_ppo --run runs/skyjo/col --hours 0.7 \
  --width 256 --depth 2 --lr 1e-3 --anneal 7e7
```

`skyjo_critic` then trains a sharper judge of positions for a finished agent, which
`agents/skyjo_lookahead.py` uses to search one turn ahead exactly (about 2 more points).
`skyjo_distill` teaches an agent its own lookahead's choices.

To put a trained agent in the web app, export its checkpoint:

```sh
.venv/bin/python -c "from table_peak.agents.skyjo_neural import export; export('runs/skyjo/col/last.pt')"
```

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
