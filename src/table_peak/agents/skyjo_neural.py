"""The trained two-player Skyjo agent, playing on the reference engine.

The network was trained on the fast simulator, so each state is translated into a simulator row
and the chosen move back. The network sees only public knowledge: the encoder uses face-down
cards and the deck only as a count of cards nobody can see.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from table_peak.games.base import Action, State
from table_peak.games.skyjo import actions as sk
from table_peak.games.skyjo import fast
from table_peak.training.skyjo_env import OBS_SIZE, encode_batch
from table_peak.training.skyjo_ppo import build

WEIGHTS = Path(__file__).parent / "weights" / "skyjo.pt"
COLUMNS = 4
_TURN_ENDS = (
    sk.ActionKind.TAKE_DISCARD_AND_REPLACE,
    sk.ActionKind.REPLACE_FROM_HAND,
    sk.ActionKind.DISCARD_AND_FLIP,
)


def export(checkpoint: str | Path, out: str | Path = WEIGHTS) -> None:
    """Keep only what playing needs from a training checkpoint, in half precision."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    net = {k: v.half() if v.is_floating_point() else v for k, v in saved["net"].items()}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    table = torch.from_numpy(saved["table"]).float()
    torch.save({"config": saved["config"], "net": net, "table": table}, out)


@cache
def load_net(path: Path = WEIGHTS) -> torch.nn.Module:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = build(saved["config"])
    net.load_state_dict(saved["net"])
    return net.eval()


@cache
def load_table(path: Path = WEIGHTS) -> np.ndarray:
    """The chance of winning the game between rounds: see ``skyjo_env.win_chance``."""
    table: np.ndarray = torch.load(path, map_location="cpu", weights_only=True)["table"].numpy()
    return table.astype(np.float64)


def observe(row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The network's view of a simulator row: observation, legal moves, order of the slots."""
    obs = np.zeros((1, OBS_SIZE), dtype=np.float32)
    mask = np.zeros((1, fast.NUM_ACTIONS), dtype=np.bool_)
    order = np.zeros((1, fast.SLOTS), dtype=np.int64)
    encode_batch(row[None], obs, mask, order)
    return obs, mask, order


def to_row(inner: Any, totals: tuple[int, int] = (0, 0)) -> np.ndarray:
    """The simulator row for a two-player ``SkyjoState`` in main play.

    The reference engine drops cleared columns and renumbers the slots; here the columns that
    are left come first and the others are marked GONE.
    """
    if inner._num_players != 2:
        raise ValueError("the trained Skyjo agent plays two-player games only")
    row = np.zeros(fast.ROW, dtype=np.int16)
    row[fast.PLAYERS] = 2
    row[fast.TOTAL : fast.TOTAL + 2] = totals
    for p, grid in enumerate(inner._grids):
        row[fast.STATUS + p * fast.SLOTS : fast.STATUS + (p + 1) * fast.SLOTS] = fast.GONE
        for slot in range(grid.num_slots):
            place = p * fast.SLOTS + _to_fast_slot(slot, grid.num_columns)
            up = grid.is_face_up(slot)
            row[fast.VAL + place] = grid.value(slot) if up else grid.hidden_value(slot)
            row[fast.STATUS + place] = fast.UP if up else fast.HIDDEN
    deck = list(inner._remaining_deck_counts.elements())
    row[fast.DECK : fast.DECK + len(deck)] = deck
    row[fast.DECK_LEFT] = len(deck)
    pile = inner._discard_pile
    row[fast.PILE : fast.PILE + len(pile)] = pile
    row[fast.PILE_SIZE] = len(pile)
    row[fast.CURRENT] = inner._current_player_index
    row[fast.PHASE] = fast.TURN if inner._drawn_card is None else fast.DRAWN
    row[fast.CARD] = inner._drawn_card or 0
    row[fast.ENDER] = -1 if inner._round_ender is None else inner._round_ender
    row[fast.TURNS] = sum(
        step.player >= 0 and sk.decode(step.action).kind in _TURN_ENDS
        for step in inner.full_history()
    )
    return row


def _to_fast_slot(slot: int, columns: int) -> int:
    return slot // columns * COLUMNS + slot % columns


def to_action(move: int, inner: Any) -> Action:
    """The reference engine's action for a simulator move."""
    if move == 0:
        return sk.encode_draw_deck()
    flip = move >= fast.FLIP
    place = move - (fast.FLIP if flip else fast.PLACE)
    columns = inner._grids[inner._current_player_index].num_columns
    slot = place // COLUMNS * columns + place % COLUMNS
    if flip:
        return sk.encode_discard_and_flip(slot)
    if inner._drawn_card is None:
        return sk.encode_take_discard_and_replace(slot)
    return sk.encode_replace_from_hand(slot)


class SkyjoNeuralAgent:
    """Implements the Agent Protocol. ``totals`` are both seats' points before this round."""

    def __init__(self, totals: tuple[int, int] = (0, 0), net: torch.nn.Module | None = None):
        self._totals = totals
        self._net = net if net is not None else load_net()

    def act(self, state: State) -> Action:
        legal = state.legal_actions()
        if sk.decode(legal[0]).kind == sk.ActionKind.REVEAL_INITIAL:
            return sk.encode_reveal_initial(0, 1)  # two different columns, as in training
        inner = cast(Any, state).inner
        obs, mask, order = observe(to_row(inner, self._totals))
        with torch.no_grad():
            logits, _ = self._net(torch.from_numpy(obs), torch.from_numpy(mask))
        move = int(logits.argmax(-1))
        if move > 0:  # from the network's sorted slot to the simulator's
            base = fast.FLIP if move >= fast.FLIP else fast.PLACE
            move = base + int(order[0, move - base])
        return to_action(move, inner)
