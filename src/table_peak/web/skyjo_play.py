"""Build a web GameSession for Skyjo: human at seat 0, bots elsewhere.

`state` is one round. The session keeps the points of earlier rounds in `totals`, and
`start_next_round` deals again until someone reaches 100. The bots are Random, or the trained
agent for two players.

The deal is auto-resolved by the adapter, dropping the human onto their own
SETUP_COMMIT turn so they pick which two cards to reveal. Bot setup commits are
resolved for them (see `advance_bot_setup`). Unlike TTT, bots are *not*
fast-forwarded in main play: the human clicks "Next" to step through one bot turn
at a time so every move is visible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, cast

from table_peak.agents.base import Agent
from table_peak.agents.random import RandomAgent
from table_peak.agents.skyjo_neural import SkyjoNeuralAgent
from table_peak.agents.skyjo_review import Decision, review
from table_peak.games.base import PlayerId
from table_peak.games.skyjo import SkyjoGameWrapper
from table_peak.games.skyjo import actions as sk
from table_peak.web.sessions import GameSession

HUMAN_SEAT = 0
GAME_END = 100


def _in_setup(state: Any) -> bool:
    legal = list(state.legal_actions())
    return bool(legal) and all(sk.decode(a).kind == sk.ActionKind.REVEAL_INITIAL for a in legal)


def advance_bot_setup(session: GameSession) -> None:
    """Resolve bot SETUP_COMMIT turns, stopping at the human's setup turn or main play.

    Bots pick their two reveal slots via their own agent. No-op once setup is over
    (so it is safe to call after every human move).
    """
    while not session.state.is_terminal and _in_setup(session.state):
        seat = session.state.current_player
        agent = session.agents.get(seat)
        if agent is None:
            return
        session.state = session.state.apply_action(agent.act(session.state))


def new_skyjo_session(num_players: int, seed: int = 0, trained: bool = False) -> GameSession:
    if not 2 <= num_players <= 8:
        raise ValueError(f"num_players must be in [2, 8], got {num_players}")
    if trained and num_players != 2:
        raise ValueError("the trained agent plays two-player games only")
    state = SkyjoGameWrapper(num_players=num_players, seed=seed).new_initial_state()
    agents: dict[PlayerId, Agent | None] = {HUMAN_SEAT: None}
    for p in range(num_players):
        if p != HUMAN_SEAT:
            agents[p] = SkyjoNeuralAgent() if trained else RandomAgent(random.Random(seed + 1 + p))
    totals = dict.fromkeys(range(num_players), 0)
    session = GameSession(game="skyjo", state=state, agents=agents, totals=totals)
    # Human (seat 0) commits first, so this is a no-op today; kept for robustness
    # if seat order ever changes. Leaves the human on their setup-reveal turn.
    advance_bot_setup(session)
    return session


def totals_now(session: GameSession) -> dict[PlayerId, int]:
    """Everyone's points, with the current round's once it is over."""
    totals = session.totals or dict.fromkeys(session.agents, 0)
    if not session.state.is_terminal:
        return dict(totals)
    scores = cast(Any, session.state).inner.round_scores()
    return {p: totals[p] + scores[p] for p in totals}


def is_game_over(session: GameSession) -> bool:
    return session.state.is_terminal and max(totals_now(session).values()) >= GAME_END


def start_next_round(session: GameSession, seed: int) -> None:
    """Bank the finished round's points and deal again; whoever ended the round starts."""
    if not session.state.is_terminal or is_game_over(session):
        raise ValueError("no next round: the round is not over, or the game is")
    totals = totals_now(session)
    ender = cast(Any, session.state).inner._round_ender
    game = SkyjoGameWrapper(num_players=len(totals), seed=seed, starting_player=ender)
    session.totals = totals
    session.state = game.new_initial_state()
    session.last_event = None
    for p, agent in session.agents.items():
        if isinstance(agent, SkyjoNeuralAgent):
            session.agents[p] = SkyjoNeuralAgent((totals[0], totals[1]))
    advance_bot_setup(session)


@dataclass(frozen=True, slots=True)
class RoundReview:
    summary: tuple[tuple[str, int, float], ...]  # name, decisions, average cost in points
    mistakes: tuple[Decision, ...]  # the human's, costliest first


def review_round(session: GameSession, worst: int = 5) -> RoundReview:
    """Score every decision of the finished round, for both players."""
    if not session.state.is_terminal or len(session.agents) != 2:
        raise ValueError("only finished two-player rounds can be reviewed")
    totals = session.totals or {0: 0, 1: 0}
    decisions = review(cast(Any, session.state).inner, (totals[0], totals[1]))
    summary = []
    for seat in sorted(session.agents):
        costs = [100 * d.cost for d in decisions if d.seat == seat]
        name = "You" if session.agents[seat] is None else f"Bot {seat}"
        summary.append((name, len(costs), sum(costs) / max(len(costs), 1)))
    # Costs within the margin of error may be no mistakes at all.
    clear = [d for d in decisions if session.agents[d.seat] is None and d.cost > d.margin]
    clear.sort(key=lambda d: -d.cost)
    return RoundReview(tuple(summary), tuple(clear[:worst]))


def advance_one_bot_turn(session: GameSession) -> None:
    """Apply exactly one bot's full turn (1 action, or draw + follow-up).

    Records a human-readable note in `session.last_event`. No-op if the game is
    over or the current seat is the human.
    """
    state = session.state
    if state.is_terminal:
        return
    seat = state.current_player
    agent = session.agents.get(seat)
    if agent is None:
        return
    steps: list[tuple[Any, int]] = []
    while not state.is_terminal and state.current_player == seat:
        action = agent.act(state)
        steps.append((state, action))
        state = state.apply_action(action)
    session.state = state
    session.last_event = _describe_bot_turn(seat, steps)


def _describe_bot_turn(seat: int, steps: list[tuple[Any, int]]) -> str:
    """Turn a captured (state-before, action) sequence into one short sentence."""
    parts: list[str] = []
    for state_before, action_id in steps:
        a = sk.decode(action_id)
        inner = state_before.inner
        if a.kind == sk.ActionKind.TAKE_DISCARD_AND_REPLACE:
            top = inner._discard_pile[-1] if inner._discard_pile else "?"
            parts.append(f"took {top} from the discard into slot {a.slot}")
        elif a.kind == sk.ActionKind.DRAW_DECK:
            parts.append("drew from the deck")
        elif a.kind == sk.ActionKind.REPLACE_FROM_HAND:
            parts.append(f"kept {inner._drawn_card} in slot {a.slot}")
        elif a.kind == sk.ActionKind.DISCARD_AND_FLIP:
            parts.append(f"discarded it and flipped slot {a.slot}")
    if not parts:
        return f"Bot {seat} passed."
    return f"Bot {seat} " + ", then ".join(parts) + "."
