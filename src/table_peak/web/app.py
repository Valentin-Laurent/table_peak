"""FastAPI app — driving adapter for the table_peak web UI."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from table_peak.agents.base import Agent
from table_peak.games.base import PlayerId
from table_peak.games.quoridor import QuoridorGameWrapper
from table_peak.games.tic_tac_toe import TicTacToe
from table_peak.web.agents import AGENT_REGISTRY
from table_peak.web.renderers import RENDERERS
from table_peak.web.renderers import skyjo as skyjo_renderer
from table_peak.web.sessions import GameSession, InMemorySessionStore, advance_bots
from table_peak.web.skyjo_play import (
    advance_bot_setup,
    advance_one_bot_turn,
    is_game_over,
    new_skyjo_session,
    review_round,
    start_next_round,
    totals_now,
)

_TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

_store = InMemorySessionStore()


def get_store() -> InMemorySessionStore:
    """FastAPI dependency. Tests override via app.dependency_overrides."""
    return _store


app = FastAPI(title="table_peak — Web UI")


def _build_agent(name: str) -> Agent | None:
    if name == "Human":
        return None
    factory = AGENT_REGISTRY.get(name)
    if factory is None:
        raise HTTPException(status_code=400, detail=f"Unknown agent: {name}")
    return factory()


def _render(
    session: GameSession,
    game_id: str,
    *,
    armed: bool = False,
    reveal_first: int | None = None,
    threshold: float | None = None,
) -> Any:
    if session.game == "skyjo":
        return skyjo_renderer.render(
            session.state,
            session.agents,
            game_id,
            armed=armed,
            reveal_first=reveal_first,
            threshold=threshold,
            last_event=session.last_event,
            totals=totals_now(session),
            game_over=is_game_over(session),
        )
    render_fn = RENDERERS.get(session.game)
    if render_fn is None:
        raise HTTPException(status_code=500, detail=f"No renderer for game: {session.game}")
    return render_fn(session.state, session.agents, game_id)


@app.get("/", response_class=HTMLResponse)
def new_game_form(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "new_game.html")


@app.post("/games")
def create_game(
    store: Annotated[InMemorySessionStore, Depends(get_store)],
    game: Annotated[str, Form()] = "tic_tac_toe",
    x_agent: Annotated[str, Form()] = "Human",
    o_agent: Annotated[str, Form()] = "Random",
    num_players: Annotated[int, Form()] = 2,
    bots: Annotated[str, Form()] = "Random",
) -> RedirectResponse:
    if game == "skyjo":
        if not 2 <= num_players <= 8:
            raise HTTPException(status_code=400, detail="num_players must be in [2, 8]")
        if bots not in ("Random", "Trained") or (bots == "Trained" and num_players != 2):
            raise HTTPException(status_code=400, detail="The trained agent needs 2 players")
        session = new_skyjo_session(
            num_players=num_players, seed=secrets.randbelow(2**31), trained=bots == "Trained"
        )
    elif game == "tic_tac_toe":
        agents: dict[PlayerId, Agent | None] = {
            0: _build_agent(x_agent),
            1: _build_agent(o_agent),
        }
        session = GameSession(
            game="tic_tac_toe",
            state=TicTacToe().new_initial_state(),
            agents=agents,
        )
    elif game == "quoridor":
        agents = {
            0: _build_agent(x_agent),
            1: _build_agent(o_agent),
        }
        session = GameSession(
            game="quoridor",
            state=QuoridorGameWrapper(seed=secrets.randbelow(2**31)).new_initial_state(),
            agents=agents,
        )
    else:
        raise HTTPException(status_code=400, detail=f"Unknown game: {game}")
    game_id = store.create(session)
    return RedirectResponse(url=f"/games/{game_id}", status_code=303)


@app.get("/games/{game_id}", response_class=HTMLResponse)
def game_page(
    game_id: str,
    request: Request,
    store: Annotated[InMemorySessionStore, Depends(get_store)],
) -> HTMLResponse:
    session = store.get(game_id)
    if session is None:
        raise HTTPException(status_code=404)
    # Skyjo steps bots one turn at a time via the "Next" button; TTT fast-forwards.
    if session.game != "skyjo":
        advance_bots(session)
        store.save(game_id, session)
    view = _render(session, game_id)
    return templates.TemplateResponse(request, "game.html", {"view": view})


@app.post("/games/{game_id}/move", response_class=HTMLResponse)
def submit_move(
    game_id: str,
    request: Request,
    action: Annotated[int, Form()],
    store: Annotated[InMemorySessionStore, Depends(get_store)],
) -> HTMLResponse:
    session = store.get(game_id)
    if session is None:
        raise HTTPException(status_code=404)
    if session.state.is_terminal:
        raise HTTPException(status_code=409, detail="Game is over")
    if session.agents[session.state.current_player] is not None:
        raise HTTPException(status_code=409, detail="Not your turn")
    if action not in session.state.legal_actions():
        raise HTTPException(status_code=400, detail=f"Illegal action: {action}")
    session.state = session.state.apply_action(action)
    if session.game != "skyjo":
        advance_bots(session)
    else:
        session.last_event = None  # a human move clears the stale bot note
        advance_bot_setup(session)  # finish bot setup after the human commits; no-op later
    store.save(game_id, session)
    view = _render(session, game_id)
    partial = view.partial
    return templates.TemplateResponse(request, partial, {"view": view})


@app.post("/games/{game_id}/next", response_class=HTMLResponse)
def next_turn(
    game_id: str,
    request: Request,
    store: Annotated[InMemorySessionStore, Depends(get_store)],
) -> HTMLResponse:
    session = store.get(game_id)
    if session is None:
        raise HTTPException(status_code=404)
    if session.state.is_terminal:
        raise HTTPException(status_code=409, detail="Game is over")
    if session.agents[session.state.current_player] is None:
        raise HTTPException(status_code=409, detail="It is your turn")
    advance_one_bot_turn(session)
    store.save(game_id, session)
    view = _render(session, game_id)
    return templates.TemplateResponse(request, view.partial, {"view": view})


@app.post("/games/{game_id}/round", response_class=HTMLResponse)
def next_round(
    game_id: str,
    request: Request,
    store: Annotated[InMemorySessionStore, Depends(get_store)],
) -> HTMLResponse:
    """Skyjo: deal the next round of a game to 100 points."""
    session = store.get(game_id)
    if session is None:
        raise HTTPException(status_code=404)
    if session.game != "skyjo" or not session.state.is_terminal:
        raise HTTPException(status_code=409, detail="The round is not over")
    if is_game_over(session):
        raise HTTPException(status_code=409, detail="Game is over")
    start_next_round(session, seed=secrets.randbelow(2**31))
    store.save(game_id, session)
    view = _render(session, game_id)
    return templates.TemplateResponse(request, view.partial, {"view": view})


@app.get("/games/{game_id}/review", response_class=HTMLResponse)
def round_review(
    game_id: str,
    request: Request,
    store: Annotated[InMemorySessionStore, Depends(get_store)],
) -> HTMLResponse:
    """Skyjo: what each decision of the finished round cost. Takes some seconds."""
    session = store.get(game_id)
    if session is None:
        raise HTTPException(status_code=404)
    if session.game != "skyjo" or not session.state.is_terminal or len(session.agents) != 2:
        raise HTTPException(status_code=409, detail="Only finished two-player rounds")
    return templates.TemplateResponse(
        request, "_skyjo_review.html", {"review": review_round(session)}
    )


@app.get("/games/{game_id}/board", response_class=HTMLResponse)
def board_fragment(
    game_id: str,
    request: Request,
    store: Annotated[InMemorySessionStore, Depends(get_store)],
    armed: str | None = None,
    reveal_first: int | None = None,
    threshold: float | None = None,
) -> HTMLResponse:
    session = store.get(game_id)
    if session is None:
        raise HTTPException(status_code=404)
    # `armed` (any value) = place-mode; `reveal_first` = the first slot picked in setup.
    view = _render(
        session, game_id, armed=(armed is not None), reveal_first=reveal_first, threshold=threshold
    )
    return templates.TemplateResponse(request, view.partial, {"view": view})
