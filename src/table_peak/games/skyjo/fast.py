"""Fast Skyjo simulator for training and evaluation (numba).

The pyspiel engine in ``state.py`` is the reference for the rules; this module trades its
readability for speed and adds what it lacks: full games to 100 points. The two are checked
against each other in ``tests/games/skyjo/test_fast.py``.

One environment is one row of an int16 array, so a batch is a plain 2-D array that numba can
step in parallel. Unlike the reference grid, eliminated columns keep their slots, marked GONE.

Actions (25):
  0          draw from the deck                 (phase TURN)
  1 + slot   put the card in ``slot``           (TURN: take the discard; DRAWN: keep the draw)
  13 + slot  discard the draw and flip ``slot`` (phase DRAWN)

The two starting reveals are not a decision here: slots are exchangeable, so the only real
choice is "same column or not", which is a per-game option (``SETUP``).

Starting player: highest reveal in the first round (ties broken by draw order); in later
rounds, the player who ended the previous one.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

MAX_PLAYERS = 8
SLOTS = 12
NUM_ACTIONS = 25
PLACE = 1
FLIP = 13
MIN_CARD = -2
NUM_VALUES = 15
DECK_SIZE = 150
COUNTS = np.array([5, 10, 15] + [10] * 12, dtype=np.int64)
TARGET = 100

HIDDEN, UP, GONE = 0, 1, 2
TURN, DRAWN, ROUND_OVER = 0, 1, 2

# Row layout
VAL = 0
STATUS = VAL + MAX_PLAYERS * SLOTS
DECK = STATUS + MAX_PLAYERS * SLOTS
PILE = DECK + DECK_SIZE
TOTAL = PILE + DECK_SIZE
SCORE = TOTAL + MAX_PLAYERS  # scores of the round that just ended
PLAYERS = SCORE + MAX_PLAYERS
DECK_LEFT = PLAYERS + 1  # the deck is drawn from its end
PILE_SIZE = PLAYERS + 2
CURRENT = PLAYERS + 3
PHASE = PLAYERS + 4
CARD = PLAYERS + 5  # the drawn card, meaningful in phase DRAWN
ENDER = PLAYERS + 6  # -1 until someone has no face-down card
ROUND = PLAYERS + 7
SETUP = PLAYERS + 8  # bit p set: player p reveals two cards of the same column
TURNS = PLAYERS + 9
ROW = PLAYERS + 10


@njit(cache=True)
def _next(rng):
    """xorshift64*: one stream per environment, so a seed fixes every shuffle."""
    x = rng[0]
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    rng[0] = x
    return (x * np.uint64(2685821657736338717)) >> np.uint64(33)


@njit(cache=True)
def _shuffle(cards, n, rng):
    for i in range(n - 1, 0, -1):
        j = np.int64(_next(rng) % np.uint64(i + 1))
        cards[i], cards[j] = cards[j], cards[i]


@njit(cache=True)
def _refill(s, rng):
    """Turn the pile, except its top card, into the new deck."""
    n = s[PILE_SIZE]
    top = s[PILE + n - 1]
    for i in range(n - 1):
        s[DECK + i] = s[PILE + i]
    s[DECK_LEFT] = n - 1
    s[PILE] = top
    s[PILE_SIZE] = 1
    _shuffle(s[DECK : DECK + DECK_SIZE], n - 1, rng)


@njit(cache=True)
def _draw(s, rng):
    if s[DECK_LEFT] == 0:
        _refill(s, rng)
    s[DECK_LEFT] -= 1
    return s[DECK + s[DECK_LEFT]]


@njit(cache=True)
def _discard(s, card):
    s[PILE + s[PILE_SIZE]] = card
    s[PILE_SIZE] += 1


@njit(cache=True)
def start_round(s, rng):
    """Shuffle, deal, reveal two cards each and pick the starting player."""
    players = s[PLAYERS]
    k = 0
    for i in range(NUM_VALUES):
        for _ in range(COUNTS[i]):
            s[DECK + k] = i + MIN_CARD
            k += 1
    _shuffle(s[DECK : DECK + DECK_SIZE], DECK_SIZE, rng)
    s[DECK_LEFT] = DECK_SIZE
    s[PILE_SIZE] = 0
    for i in range(SLOTS):
        for p in range(players):
            s[VAL + p * SLOTS + i] = _draw(s, rng)
            s[STATUS + p * SLOTS + i] = HIDDEN
    _discard(s, _draw(s, rng))

    best, starter = -100, 0
    for p in range(players):
        second = 4 if (s[SETUP] >> p) & 1 else 1
        s[STATUS + p * SLOTS] = UP
        s[STATUS + p * SLOTS + second] = UP
        reveal = s[VAL + p * SLOTS] + s[VAL + p * SLOTS + second]
        if reveal > best:
            best, starter = reveal, p
    if s[ROUND] > 0:
        starter = s[ENDER]
    else:
        tied = np.zeros(MAX_PLAYERS, dtype=np.bool_)
        left = 0
        for p in range(players):
            second = 4 if (s[SETUP] >> p) & 1 else 1
            tied[p] = s[VAL + p * SLOTS] + s[VAL + p * SLOTS + second] == best
            left += tied[p]
        while left > 1:
            cards = np.full(MAX_PLAYERS, -100)
            for p in range(players):
                if tied[p]:
                    cards[p] = _draw(s, rng)
                    _discard(s, cards[p])
            top = cards.max()
            left = 0
            for p in range(players):
                tied[p] = tied[p] and cards[p] == top
                left += tied[p]
        for p in range(players):
            if tied[p]:
                starter = p
    s[CURRENT] = starter
    s[PHASE] = TURN
    s[ENDER] = -1
    s[TURNS] = 0


@njit(cache=True)
def _clear_columns(s, p, to_pile):
    b, u = VAL + p * SLOTS, STATUS + p * SLOTS
    for c in range(4):
        if (
            s[u + c] == UP
            and s[u + c + 4] == UP
            and s[u + c + 8] == UP
            and s[b + c] == s[b + c + 4] == s[b + c + 8]
        ):
            for r in range(3):
                s[u + c + 4 * r] = GONE
                if to_pile:
                    _discard(s, s[b + c])


@njit(cache=True)
def _finish_round(s):
    players, ender = s[PLAYERS], s[ENDER]
    for p in range(players):
        u = STATUS + p * SLOTS
        for i in range(SLOTS):
            if s[u + i] == HIDDEN:
                s[u + i] = UP
        _clear_columns(s, p, False)
        total = 0
        for i in range(SLOTS):
            if s[u + i] == UP:
                total += s[VAL + p * SLOTS + i]
        s[SCORE + p] = total
    mine = s[SCORE + ender]
    for p in range(players):
        if p != ender and s[SCORE + p] <= mine:
            s[SCORE + ender] = max(2 * mine, 0)
            break
    for p in range(players):
        s[TOTAL + p] += s[SCORE + p]
    s[PHASE] = ROUND_OVER


@njit(cache=True)
def step(s, action, rng):
    """Apply a legal action. The round's end leaves phase ROUND_OVER and fills SCORE."""
    p = s[CURRENT]
    b, u = VAL + p * SLOTS, STATUS + p * SLOTS
    if action == 0:
        s[CARD] = _draw(s, rng)
        s[PHASE] = DRAWN
        return
    if action >= FLIP:
        _discard(s, s[CARD])
        s[u + action - FLIP] = UP
    else:
        slot = action - PLACE
        if s[PHASE] == TURN:
            s[PILE_SIZE] -= 1
            card = s[PILE + s[PILE_SIZE]]
        else:
            card = s[CARD]
        _discard(s, s[b + slot])
        s[b + slot] = card
        s[u + slot] = UP
    _clear_columns(s, p, True)
    s[TURNS] += 1
    if s[ENDER] < 0:
        hidden = False
        for i in range(SLOTS):
            hidden = hidden or s[u + i] == HIDDEN
        if not hidden:
            s[ENDER] = p
    s[CURRENT] = (p + 1) % s[PLAYERS]
    s[PHASE] = TURN
    if s[ENDER] == s[CURRENT]:
        _finish_round(s)


@njit(cache=True)
def is_legal(s, action):
    u = STATUS + s[CURRENT] * SLOTS
    if action == 0:
        return s[PHASE] == TURN
    if action < FLIP:
        return s[u + action - PLACE] != GONE
    return s[PHASE] == DRAWN and s[u + action - FLIP] == HIDDEN


@njit(cache=True)
def game_over(s):
    return s[TOTAL : TOTAL + s[PLAYERS]].max() >= TARGET


@njit(cache=True)
def next_round(s, rng):
    s[ROUND] += 1
    start_round(s, rng)


@njit(cache=True)
def unseen_counts(s, out):
    """Cards no player can see: face-down in the grids or in the deck. Public knowledge."""
    out[:] = 0
    for i in range(s[DECK_LEFT]):
        out[s[DECK + i] - MIN_CARD] += 1
    for p in range(s[PLAYERS]):
        for i in range(SLOTS):
            if s[STATUS + p * SLOTS + i] == HIDDEN:
                out[s[VAL + p * SLOTS + i] - MIN_CARD] += 1


@njit(cache=True)
def start_game(s, players, setup, rng):
    s[:] = 0
    s[PLAYERS] = players
    s[SETUP] = setup
    start_round(s, rng)


@njit(cache=True)
def _seed(seed):
    """splitmix64, so that neighbouring seeds give unrelated streams."""
    z = np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return (z ^ (z >> np.uint64(31))) | np.uint64(1)


@njit(cache=True, parallel=True)
def _start_games(states, rngs, seeds, players, setup):
    for i in prange(len(states)):
        rngs[i, 0] = _seed(seeds[i])
        start_game(states[i], players, setup, rngs[i])


def new_games(seeds, players=2, setup=0):
    """A batch of games. Equal seeds give equal shuffles, for as long as play agrees."""
    if not 2 <= players <= MAX_PLAYERS:
        raise ValueError(f"players={players} out of [2, {MAX_PLAYERS}]")
    seeds = np.asarray(seeds, dtype=np.int64)
    states = np.zeros((len(seeds), ROW), dtype=np.int16)
    rngs = np.zeros((len(seeds), 1), dtype=np.uint64)
    _start_games(states, rngs, seeds, players, setup)
    return states, rngs
