"""Exact one-turn lookahead on top of a trained Skyjo network.

A turn has two sources of luck: the card drawn and the face-down card it turns up. Both are
averaged exactly over the cards still unseen, and every option is valued by the network at the
same kind of position, right after our turn. That matters: a critic's small constant bias then
cancels, whereas comparing positions of different kinds (before and after a draw) let the bias
decide the move.

The policy prunes: after each possible draw only moves it finds plausible are examined.
Hidden cards are never read; a move that ends the round is scored over random redeals.
"""

from __future__ import annotations

import numpy as np
import torch
from numba import njit, prange

from table_peak.games.skyjo.fast import (
    CARD,
    CURRENT,
    DECK,
    DECK_LEFT,
    DRAWN,
    ENDER,
    FLIP,
    HIDDEN,
    MIN_CARD,
    NUM_ACTIONS,
    NUM_VALUES,
    PHASE,
    PLACE,
    PLAYERS,
    ROW,
    SLOTS,
    STATUS,
    TOTAL,
    TURN,
    TURNS,
    VAL,
    _next,
    step,
    unseen_counts,
)
from table_peak.training.skyjo_env import OBS_SIZE, _encode, _real_action, encode_batch, win_chance

DRAWS = NUM_VALUES + 1  # row 0: the card already known; row 1 + k: drawing card k
MAX_LEAVES = 4096
REDEALS = 48


@njit(cache=True)
def _unseen_places(s, where):
    n = 0
    for i in range(s[DECK_LEFT]):
        where[n] = DECK + i
        n += 1
    for i in range(s[PLAYERS] * SLOTS):
        if s[STATUS + i] == HIDDEN:
            where[n] = VAL + i
            n += 1
    return n


@njit(cache=True)
def _put(s, place, card):
    """Make the unseen card at ``place`` equal ``card`` by swapping with another unseen one."""
    if s[place] == card:
        return
    where = np.zeros(ROW, dtype=np.int64)
    for i in range(_unseen_places(s, where)):
        if s[where[i]] == card:
            s[where[i]], s[place] = s[place], card
            return


@njit(cache=True)
def _final_value(s, action, me, before, table, rng):
    """Mean change in the chance of winning when ``action`` ends the round."""
    rng = rng.copy()  # every option meets the same redeals
    total = 0.0
    t = np.zeros(ROW, dtype=np.int16)
    where = np.zeros(ROW, dtype=np.int64)
    n = _unseen_places(s, where)
    for _ in range(REDEALS):
        t[:] = s
        for i in range(n - 1, 0, -1):
            j = np.int64(_next(rng) % np.uint64(i + 1))
            a, b = where[i], where[j]
            t[a], t[b] = t[b], t[a]
        step(t, action, rng)
        after = win_chance(table, t[TOTAL + me], t[TOTAL + 1 - me], int(t[ENDER] == me))
        total += after - before
    return total / REDEALS


@njit(cache=True)
def _drawn(s, k):
    """The state after drawing card number ``k`` (which must be unseen)."""
    t = s.copy()
    _put(t, DECK + t[DECK_LEFT] - 1, k + MIN_CARD)
    t[DECK_LEFT] -= 1
    t[CARD] = k + MIN_CARD
    t[PHASE] = DRAWN
    return t


@njit(cache=True, parallel=True)
def _draws(states, obs, masks, prob):
    """Encode the decision after each possible draw, for states at the start of a turn."""
    for i in prange(len(states)):
        s = states[i]
        counts = np.zeros(NUM_VALUES, dtype=np.int64)
        order = np.zeros(SLOTS, dtype=np.int64)
        unseen_counts(s, counts)
        for k in range(NUM_VALUES):
            prob[i, k] = counts[k] / counts.sum()
            if counts[k] == 0 or s[DECK_LEFT] == 0:
                obs[i, k], masks[i, k] = 0, False
                masks[i, k, 0] = True
            else:
                _encode(_drawn(s, k), obs[i, k], masks[i, k], order)


@njit(cache=True)
def _expand(s, wanted, table, scale, rng, obs, masks, row_of, action_of, weight, exact, q):
    """Leaves for every wanted (draw, action). Finished ones go straight into q."""
    me = s[CURRENT]
    first = me if s[TURNS] % 2 == 0 else 1 - me
    before = win_chance(table, s[TOTAL + me], s[TOTAL + 1 - me], int(first == me))
    last = s[ENDER] == 1 - me
    order, scratch = np.zeros(SLOTS, dtype=np.int64), np.zeros(SLOTS, dtype=np.int64)
    counts = np.zeros(NUM_VALUES, dtype=np.int64)
    n = 0
    for d in range(DRAWS):
        if not wanted[d].any():
            continue
        base = s if d == 0 else _drawn(s, d - 1)
        _encode(base, obs[n], masks[n], order)
        unseen_counts(base, counts)
        unseen = counts.sum()
        for a in range(1, NUM_ACTIONS):
            if not wanted[d, a]:
                continue
            real = _real_action(a, order)
            slot = real - (FLIP if real >= FLIP else PLACE)
            if last:
                q[d, a] = scale * _final_value(base, real, me, before, table, rng)
                exact[d, a] = True
                continue
            turns_up = base[STATUS + me * SLOTS + slot] == HIDDEN
            for k in range(NUM_VALUES if turns_up else 1):
                if turns_up and counts[k] == 0:
                    continue
                t = base.copy()
                if turns_up:
                    _put(t, VAL + me * SLOTS + slot, k + MIN_CARD)
                step(t, real, rng)
                _encode(t, obs[n], masks[n], scratch)
                row_of[n], action_of[n] = d, a
                weight[n] = counts[k] / unseen if turns_up else 1.0
                n += 1
    return n


@njit(cache=True, parallel=True)
def _expand_all(
    states, wanted, table, scale, rngs, obs, masks, row_of, action_of, weight, exact, q, sizes
):
    for i in prange(len(states)):
        sizes[i] = _expand(
            states[i], wanted[i], table, scale, rngs[i],
            obs[i], masks[i], row_of[i], action_of[i], weight[i], exact[i], q[i],
        )  # fmt: skip


class Lookahead:
    """Chooses moves for batches of states. ``critic`` defaults to the policy's own value."""

    def __init__(self, net, table, scale, critic=None, keep=0.02, chunk=64):
        self.net, self.table, self.scale = net, table, scale
        self.critic = critic or net
        self.keep, self.chunk = keep, chunk
        self.device = next(net.parameters()).device
        self.after_draw = None
        shape = (chunk, MAX_LEAVES)
        self.obs = np.empty((*shape, OBS_SIZE), dtype=np.float32)
        self.masks = np.empty((*shape, NUM_ACTIONS), dtype=np.bool_)
        self.row_of = np.empty(shape, dtype=np.int64)
        self.action_of = np.empty(shape, dtype=np.int64)
        self.weight = np.empty(shape)

    def _forward(self, net, obs, masks):
        a, b = torch.from_numpy(obs).to(self.device), torch.from_numpy(masks).to(self.device)
        return net(a, b)

    def _plausible(self, obs, masks):
        prob = self._forward(self.net, obs, masks)[0].softmax(-1).cpu().numpy()
        return masks & (prob >= np.minimum(self.keep, prob.max(-1, keepdims=True)))

    @torch.no_grad()
    def q_values(self, states, rngs):
        """Value of each action in the network's slot order, -inf where not examined.

        Values are the scaled change in win chance since the round began, for the player to
        move: the same scale as the network's value.
        """
        out = np.full((len(states), NUM_ACTIONS), -np.inf)
        for start in range(0, len(states), self.chunk):
            part = states[start : start + self.chunk]
            out[start : start + self.chunk] = self._chunk(part, rngs[start : start + self.chunk])
        return out

    def _chunk(self, states, rngs):
        n = len(states)
        obs = np.zeros((n, OBS_SIZE), dtype=np.float32)
        masks = np.zeros((n, NUM_ACTIONS), dtype=np.bool_)
        orders = np.zeros((n, SLOTS), dtype=np.int64)
        for i in range(n):
            _encode(states[i], obs[i], masks[i], orders[i])
        wanted = np.zeros((n, DRAWS, NUM_ACTIONS), dtype=np.bool_)
        turn = states[:, PHASE] == TURN
        can_draw = np.flatnonzero(turn & masks[:, 0] & (states[:, DECK_LEFT] > 0))
        # Every use of the discard is examined; the policy alone would hide its own mistakes.
        wanted[:, 0] = np.where(turn[:, None], masks, self._plausible(obs, masks))
        wanted[:, 0, 0] = False
        prob = np.zeros((n, NUM_VALUES))
        if len(can_draw):
            shape = (len(can_draw), NUM_VALUES)
            o = np.zeros((*shape, OBS_SIZE), dtype=np.float32)
            m = np.zeros((*shape, NUM_ACTIONS), dtype=np.bool_)
            p = np.zeros(shape)
            _draws(states[can_draw], o, m, p)
            keep = self._plausible(o.reshape(-1, OBS_SIZE), m.reshape(-1, NUM_ACTIONS))
            wanted[can_draw, 1:] = keep.reshape(*shape, NUM_ACTIONS) & (p > 0)[:, :, None]
            wanted[:, 1:, 0] = False
            prob[can_draw] = p
        q = np.zeros((n, DRAWS, NUM_ACTIONS))
        exact = np.zeros((n, DRAWS, NUM_ACTIONS), dtype=np.bool_)
        sizes = np.zeros(n, dtype=np.int64)
        _expand_all(
            states, wanted, self.table, self.scale, rngs, self.obs, self.masks,
            self.row_of, self.action_of, self.weight, exact, q, sizes,
        )  # fmt: skip
        if sizes.sum():
            leaves = np.concatenate([self.obs[i, : sizes[i]] for i in range(n)])
            legal = np.concatenate([self.masks[i, : sizes[i]] for i in range(n)])
            value = -self._forward(self.critic, leaves, legal)[1].cpu().numpy()
            at = 0
            for i in range(n):
                size = sizes[i]
                index = (self.row_of[i, :size], self.action_of[i, :size])
                np.add.at(q[i], index, self.weight[i, :size] * value[at : at + size])
                at += size
        q[~wanted] = -np.inf
        best = q[:, 0].copy()
        if len(can_draw):
            after = q[can_draw, 1:].max(-1)
            if self.after_draw is not None:
                self.after_draw.append((o[p > 0], m[p > 0], q[can_draw, 1:][p > 0]))
            best[can_draw, 0] = (prob[can_draw] * np.where(prob[can_draw] > 0, after, 0)).sum(-1)
        # With an empty deck (never seen in real play) a draw reshuffles the pile: not examined.
        return best

    def lessons(self, states, rngs):
        """(observations, masks, action values) for these states and for every possible draw.

        Looking ahead from the start of a turn also values each move after each draw, so one
        state yields up to 16 lessons for a policy to learn from.
        """
        n = len(states)
        obs = np.zeros((n, OBS_SIZE), dtype=np.float32)
        masks = np.zeros((n, NUM_ACTIONS), dtype=np.bool_)
        encode_batch(states, obs, masks, np.zeros((n, SLOTS), dtype=np.int64))
        self.after_draw = []
        best = self.q_values(states, rngs)
        parts = [(obs, masks, best), *self.after_draw]
        self.after_draw = None
        o, m, q = (np.concatenate(x) for x in zip(*parts, strict=True))
        return best, o, m, q

    def actions(self, states, rngs):
        return self.q_values(states, rngs).argmax(-1)
