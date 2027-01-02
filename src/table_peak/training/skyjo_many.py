"""Train one Skyjo agent for tables of three to eight players.

    python -m table_peak.training.skyjo_many --run runs/skyjo/many --start duel_agent.pt --hours 4

It starts from the two-player agent, which reads its own grid and one opponent's. Here that
opponent is the next player, who gets the card we leave. The other players come in through new
inputs whose weights start at zero, so training begins with a two-player expert that ignores
them, rather than from scratch.

With more than two players there is no single "best play": the agent maximises its own chance of
winning against copies of itself, as is usual, without any guarantee against other opponents.
"""

from __future__ import annotations

import argparse
from collections import deque
from typing import Any

import numpy as np
import torch
from numba import njit, prange
from torch import nn

from table_peak.agents.skyjo_bots import HEURISTIC, bot_action, rate, shares
from table_peak.games.skyjo.fast import (
    CARD,
    CURRENT,
    DECK_LEFT,
    ENDER,
    MAX_PLAYERS,
    MIN_CARD,
    NUM_ACTIONS,
    NUM_VALUES,
    PHASE,
    PILE,
    PILE_SIZE,
    PLAYERS,
    ROUND_OVER,
    SCORE,
    SETUP,
    SLOTS,
    TARGET,
    TOTAL,
    TURN,
    TURNS,
    game_over,
    new_games,
    next_round,
    start_game,
    step,
    unseen_counts,
)
from table_peak.training import skyjo_env as env
from table_peak.training.skyjo_ppo import REWARD_SCALE, ColumnNet, Trainer

REST = env.OBS_SIZE - 2 * SLOTS * env.SLOT_KINDS  # the two-player agent's other inputs
SEAT = 8  # inputs describing each player beyond the next
SEATS = MAX_PLAYERS - 2
TABLE = 12  # inputs describing the table as a whole
GRIDS = 4 * MAX_PLAYERS
MANY_SIZE = GRIDS + REST + SEATS * SEAT + TABLE
TURN_LIMIT = 60  # turns per player in a round, after which every move must turn a card face-up


@njit(cache=True)
def _number(a, b, c):
    """The rank of a sorted column content, as in ``ColumnNet``."""
    return a * (a + 1) * (a + 2) // 6 + b * (b + 1) // 2 + c


@njit(cache=True)
def _grid(s, player, mean, order, keys, contents):
    """Column contents, face-down cards, expected points."""
    env._canonical(s, player, order, keys)
    hidden, seen = 0, 0
    for i in range(SLOTS):
        hidden += keys[i] == 1
        seen += keys[i] - 2 + MIN_CARD if keys[i] >= 2 else 0
    for c in range(4):
        contents[c] = _number(keys[3 * c], keys[3 * c + 1], keys[3 * c + 2])
    return hidden, seen + hidden * mean


@njit(cache=True)
def _encode(s, obs, mask, order):
    """Column contents as numbers (own, next player, the others in turn order), then ``rest``."""
    obs[:] = 0
    mask[:] = False
    players, p = s[PLAYERS], s[CURRENT]
    counts = np.zeros(NUM_VALUES, dtype=np.int64)
    unseen_counts(s, counts)
    unseen = max(counts.sum(), 1)
    mean = 0.0
    for k in range(NUM_VALUES):
        mean += counts[k] * (k + MIN_CARD) / unseen
    turn = s[PHASE] == TURN

    rest = obs[GRIDS : GRIDS + REST]
    seats = obs[GRIDS + REST : GRIDS + REST + SEATS * SEAT]
    table = obs[GRIDS + REST + SEATS * SEAT :]
    keys, scratch = np.zeros(SLOTS, dtype=np.int64), np.zeros(SLOTS, dtype=np.int64)
    other = np.zeros(SLOTS, dtype=np.int64)
    extra = 3 * NUM_VALUES + 2
    best, fewest, lowest, mine = 1e9, SLOTS, 1000, 0.0
    for d in range(players):
        q = (p + d) % players
        contents = obs[4 * d : 4 * d + 4]
        if d == 0:
            hidden, points = _grid(s, q, mean, order, keys, contents)
            mine = points
        else:
            hidden, points = _grid(s, q, mean, scratch, other, contents)
            best, fewest = min(best, points), min(fewest, hidden)
            lowest = min(lowest, s[TOTAL + q])
        if d < 2:
            rest[extra + 3 * d] = hidden / 12
            rest[extra + 3 * d + 1] = points / 40
            rest[extra + 3 * d + 2] = s[TOTAL + q] / TARGET
        else:
            x = seats[(d - 2) * SEAT : (d - 1) * SEAT]
            x[0], x[1], x[2], x[3] = 1, hidden / 12, points / 40, s[TOTAL + q] / TARGET
            x[4] = (points - mine) / 40
            x[5] = (s[TOTAL + q] - s[TOTAL + p]) / TARGET
            x[6] = s[ENDER] == q
            x[7] = d / 8
    rest[s[PILE + s[PILE_SIZE] - 1] - MIN_CARD] = 1
    if not turn:
        rest[NUM_VALUES + s[CARD] - MIN_CARD] = 1
    for k in range(NUM_VALUES):
        rest[2 * NUM_VALUES + k] = counts[k] / 10
    rest[3 * NUM_VALUES] = turn
    rest[3 * NUM_VALUES + 1] = not turn
    rest[extra + 6] = s[ENDER] >= 0
    rest[extra + 7] = s[DECK_LEFT] / 125
    rest[extra + 8] = mean / 6
    rest[extra + 9] = rest[extra + 1] - rest[extra + 4]
    rest[extra + 10] = rest[extra + 2] - rest[extra + 5]
    rest[extra + 11] = 2 * s[TURNS] / players / 50  # as in a two-player game
    table[players - 2] = 1  # 7 sizes
    table[7] = (best - mine) / 40
    table[8] = fewest / 12
    table[9] = (lowest - s[TOTAL + p]) / TARGET
    table[10] = players / 8
    table[11] = ((s[ENDER] - p) % players) / 8 if s[ENDER] >= 0 else 0

    forced = s[TURNS] > TURN_LIMIT * players
    mask[0] = turn and not forced
    for i in range(SLOTS):
        repeat = i % 3 > 0 and keys[i] == keys[i - 1]
        if keys[i] == 0 or repeat:
            continue
        mask[1 + i] = not forced or keys[i] == 1
        mask[13 + i] = not turn and keys[i] == 1
    if not mask.any():
        mask[1] = True


@njit(cache=True, parallel=True)
def encode_batch(states, obs, masks, orders):
    for i in prange(len(states)):
        _encode(states[i], obs[i], masks[i], orders[i])


class ManyNet(ColumnNet):
    """The two-player network, plus the players beyond the next."""

    def __init__(self, width: int = 256, depth: int = 2, token: int = 64, seat: int = 64):
        super().__init__(width, depth, token, gifts=True)
        self.config = {
            "kind": "many", "width": width, "depth": depth, "token": token, "seat": seat,
        }  # fmt: skip
        self.seat = nn.Sequential(nn.Linear(token + SEAT, seat), nn.ReLU(), nn.Linear(seat, seat))
        self.others = nn.Linear(2 * seat + TABLE, width, bias=False)
        self.ending = nn.Linear(2 * seat + TABLE, width, bias=False)
        nn.init.zeros_(self.others.weight)
        nn.init.zeros_(self.ending.weight)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(obs)
        content = obs[:, :GRIDS].long()
        rest = obs[:, GRIDS : GRIDS + REST]
        seats = obs[:, GRIDS + REST : GRIDS + REST + SEATS * SEAT].reshape(n, SEATS, SEAT)
        table = obs[:, -TABLE:]
        top, drawn = rest[:, : self.CARDS], rest[:, self.CARDS : 2 * self.CARDS]
        has_drawn = drawn.sum(1, keepdim=True)
        card = ((drawn + (1 - has_drawn) * top) @ self.cards).long()

        near = content[:, :8].clone()
        near[:, 4:] += self.contents
        columns = self.alone(near) + self.paired(near * self.CARDS + card[:, None])
        summary = columns.reshape(n, 2, 4, -1).sum(2).reshape(n, -1)
        # The others do not get our discard, so only what their columns hold matters.
        far = self.alone(content[:, 8:] + self.contents).reshape(n, SEATS, 4, -1).sum(2)
        there = seats[:, :, :1]
        each = self.seat(torch.cat([far, seats], 2)) * there
        mean = each.sum(1) / there.sum(1).clamp(min=1)
        most = (each - 1e4 * (1 - there)).max(1).values
        most = torch.where(there.any(1), most, torch.zeros_like(most))
        rivals = torch.cat([mean, most, table], 1)

        # The first layer's output gains a term for the others; so does the last one's.
        h = self.body[0](torch.cat([summary, rest], 1)) + self.others(rivals)
        for layer in self.body[1:]:
            h = layer(h)
        h = h + self.ending(rivals)
        moves = self.move(torch.relu(columns[:, :4] + self.join(h)[:, None]))
        place, flip = moves[:, :, :3].reshape(n, 12), moves[:, :, 3:].reshape(n, 12)
        wanted = self.completes[content[:, 4:8]]
        mine = self.kinds[content[:, :4]].reshape(n, SLOTS)
        given = (mine[:, :, None] == wanted[:, None]).any(-1) & (mine >= 2)
        price, old = self.price(h), (mine - 2).clamp(min=0)
        place = place + given * (price[:, :1] + self.price_of(old)[:, :, 0])
        turned_down = (card[:, None] + 2 == wanted).any(-1)
        flip = flip + (turned_down * (price[:, 1] + self.price_of(card)[:, 1]))[:, None]
        logits = torch.cat([self.draw(h), place, flip], 1)
        return logits.masked_fill(~mask, -1e9), self.value(h).squeeze(-1)


def build(config: dict[str, Any]) -> ManyNet:
    return ManyNet(**{k: v for k, v in config.items() if k != "kind"})


def load(path: str) -> tuple[ManyNet, np.ndarray]:
    """The network of a checkpoint and its heat: see ``chances``."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    net = build(saved["config"])
    net.load_state_dict(saved["net"])
    return net, saved["table"]


# --- Who wins from these totals?


@njit(cache=True)
def chances(s, totals, heat, out):
    """Each player's chance of winning the game from these totals, between rounds.

    A softmax of the totals. ``heat[players, bin]`` says how many points still matter, given the
    highest total (in tens): less and less as the end comes near.
    """
    players = s[PLAYERS]
    top, low = totals[:players].max(), totals[:players].min()
    if top >= TARGET:
        tied = 0
        for p in range(players):
            tied += totals[p] == low
        for p in range(players):
            out[p] = 1.0 / tied if totals[p] == low else 0.0
        return
    h = heat[players, max(top, 0) // 10]
    total = 0.0
    for p in range(players):
        out[p] = np.exp((low - totals[p]) / h)
        total += out[p]
    out[:players] /= total


def fit_heat(totals, won, players) -> np.ndarray:
    """``totals``: one line per round and game, before the round. ``won``: final shares."""
    heat = np.full((MAX_PLAYERS + 1, 10), 20.0)
    grid = np.geomspace(3, 80, 60)
    bins = np.maximum(totals.max(1), 0) // 10
    for n in range(2, MAX_PLAYERS + 1):
        for b in range(10):
            rows = (players == n) & (bins == b)
            if rows.sum() < 200:
                heat[n, b] = heat[n, b - 1] if b else 20.0
                continue
            x, y = totals[rows, :n].astype(float), won[rows, :n]
            best = [
                (y * torch.from_numpy(-x / h).log_softmax(1).numpy()).sum(1).mean() for h in grid
            ]
            heat[n, b] = grid[int(np.argmax(best))]
    return heat


@njit(cache=True, parallel=True)
def _bot_games(states, rngs, bot, totals, won, rounds):
    for i in prange(len(states)):
        s, r = states[i], 0
        while True:
            if r < totals.shape[1]:
                totals[i, r] = s[TOTAL : TOTAL + MAX_PLAYERS]
                r += 1
            while s[PHASE] != ROUND_OVER:
                step(s, bot_action(s, bot, rngs[i]), rngs[i])
            if game_over(s):
                break
            next_round(s, rngs[i])
        rounds[i] = r
        shares(s, won[i])


def bot_heat(games=6000) -> np.ndarray:
    """A first estimate, from games between hand-written bots."""
    parts = []
    for n in range(2, MAX_PLAYERS + 1):
        states, rngs = new_games(np.arange(games) + 1000 * n, n)
        totals = np.zeros((games, 40, MAX_PLAYERS), dtype=np.int64)
        won, rounds = np.zeros((games, MAX_PLAYERS)), np.zeros(games, dtype=np.int64)
        _bot_games(states, rngs, HEURISTIC, totals, won, rounds)
        i, r = np.nonzero(np.arange(40)[None] < rounds[:, None])
        parts.append((totals[i, r], won[i], np.full(len(i), n)))
    totals, won, players = (np.concatenate(x) for x in zip(*parts, strict=True))
    return fit_heat(totals, won, players)


@njit(cache=True, parallel=True)
def step_batch(states, rngs, actions, orders, heat, rewards, dones):
    """Act in every game. At a round's end everyone is rewarded, and the next round is dealt."""
    for i in prange(len(states)):
        s, rng = states[i], rngs[i]
        step(s, env._real_action(actions[i], orders[i]), rng)
        dones[i] = s[PHASE] == ROUND_OVER
        if not dones[i]:
            continue
        players = s[PLAYERS]
        before, after = np.zeros(MAX_PLAYERS), np.zeros(MAX_PLAYERS)
        was = s[TOTAL : TOTAL + players] - s[SCORE : SCORE + players]
        chances(s, was, heat, before)
        chances(s, s[TOTAL : TOTAL + players], heat, after)
        for p in range(MAX_PLAYERS):
            rewards[i, p] = after[p] - before[p]
        if game_over(s):
            start_game(s, players, s[SETUP], rng)
        else:
            next_round(s, rng)


def advantages(values, players, rewards, dones, lam):
    """Generalised advantages when each player has their own sequence of decisions.

    Returns them with a mask of the decisions that can be judged: a player's last one before
    the recording stops has no outcome yet.
    """
    length, n = values.shape
    rows = np.arange(n)
    later = np.zeros((n, MAX_PLAYERS), dtype=np.float32)  # reward and value after a decision
    ahead = np.zeros((n, MAX_PLAYERS), dtype=np.float32)
    known = np.zeros((n, MAX_PLAYERS), dtype=np.bool_)
    out = np.zeros((length, n), dtype=np.float32)
    good = np.zeros((length, n), dtype=np.bool_)
    for t in reversed(range(length)):
        over = dones[t]
        later[over], ahead[over], known[over] = rewards[t][over], 0.0, True
        p = players[t]
        good[t] = known[rows, p]
        delta = np.where(good[t], later[rows, p] - values[t], 0.0)
        out[t] = ahead[rows, p] = delta + lam * ahead[rows, p]
        later[rows, p] = values[t]
        known[rows, p] = True
    return out, good


# --- Matches


@njit(cache=True, parallel=True)
def _advance(states, rngs, bot, seats, live):
    for i in prange(len(states)):
        s = states[i]
        while live[i]:
            if s[PHASE] == ROUND_OVER:
                if game_over(s):
                    live[i] = False
                else:
                    next_round(s, rngs[i])
            elif s[CURRENT] != seats[i]:
                step(s, bot_action(s, bot, rngs[i]), rngs[i])
            else:
                break


@torch.no_grad()
def choose(net: ManyNet, states) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched: legal moves, the network's preference for each, and the slot order."""
    n = len(states)
    obs = np.empty((n, MANY_SIZE), dtype=np.float32)
    masks = np.empty((n, NUM_ACTIONS), dtype=np.bool_)
    orders = np.empty((n, SLOTS), dtype=np.int64)
    encode_batch(states, obs, masks, orders)
    return masks, net(torch.from_numpy(obs), torch.from_numpy(masks))[0].numpy(), orders


@torch.no_grad()
def table_match(net, field, players, deals, seed=1_000_000_000) -> np.ndarray:
    """One ``net`` among bots or copies of another network, in each seat in turn.

    Games won per deal, times the number of players: 1 is the fair share.
    """
    n = players * deals
    states, rngs = new_games(seed + np.arange(n) // players, players)
    seats = np.arange(n) % players
    live = np.ones(n, dtype=np.bool_)
    while True:
        if isinstance(field, np.ndarray):
            _advance(states, rngs, field, seats, live)
        else:
            env.deal_next(states, rngs, live)
        rows = np.flatnonzero(live & (states[:, PHASE] != ROUND_OVER))
        if len(rows) == 0 and not live.any():
            break
        mine = states[rows, CURRENT] == seats[rows]
        for agent, who in ((net, rows[mine]), (field, rows[~mine])):
            if len(who):
                _, logits, orders = choose(agent, states[who])
                env.act(states, rngs, who, logits.argmax(-1), orders)
    totals = states[:, TOTAL : TOTAL + players]
    best = totals == totals.min(1, keepdims=True)
    points: np.ndarray = (best / best.sum(1, keepdims=True))[np.arange(n), seats]
    share: np.ndarray = points.reshape(-1, players).mean(1) * players
    return share


class ManyTrainer(Trainer):
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.set_up()
        self.device = "cpu"
        self.iteration, self.decisions = 0, 0
        self.net = ManyNet(args.width, args.depth)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, eps=1e-5)
        self.results = deque(maxlen=20)
        if self.checkpoint.exists():
            saved = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
            self.net.load_state_dict(saved["net"])
            self.opt.load_state_dict(saved["opt"])
            self.iteration, self.decisions = saved["iteration"], saved["decisions"]
            self.table = saved["table"]
            print(f"resumed at iteration {self.iteration}", flush=True)
        else:
            if args.start:
                old = torch.load(args.start, map_location="cpu", weights_only=False)["net"]
                unknown = self.net.load_state_dict(old, strict=False).unexpected_keys
                if unknown:
                    raise ValueError(f"{args.start} is not a two-player agent: {unknown}")
            self.table = bot_heat()
        seeds = np.random.default_rng([args.seed, self.iteration]).integers(1 << 62, size=args.envs)
        sizes = np.array(args.sizes)[np.arange(args.envs) % len(args.sizes)]
        self.states, self.rngs = new_games(seeds, 2)
        for n in set(args.sizes):
            rows = np.flatnonzero(sizes == n)
            self.states[rows], self.rngs[rows] = new_games(seeds[rows], n)
        self.planted = np.zeros(args.envs, dtype=np.bool_)

    @torch.no_grad()
    def collect(self) -> dict[str, torch.Tensor]:
        n, length = self.args.envs, self.args.steps
        obs = np.zeros((length, n, MANY_SIZE), dtype=np.float32)
        masks = np.zeros((length, n, NUM_ACTIONS), dtype=np.bool_)
        orders = np.zeros((n, SLOTS), dtype=np.int64)
        actions = np.zeros((length, n), dtype=np.int64)
        logps = np.zeros((length, n), dtype=np.float32)
        values = np.zeros((length, n), dtype=np.float32)
        players = np.zeros((length, n), dtype=np.int64)
        rewards = np.zeros((length, n, MAX_PLAYERS), dtype=np.float32)
        dones = np.zeros((length, n), dtype=np.bool_)
        for t in range(length):
            encode_batch(self.states, obs[t], masks[t], orders)
            players[t] = self.states[:, CURRENT]
            logits, value = self.net(torch.from_numpy(obs[t]), torch.from_numpy(masks[t]))
            logp = torch.log_softmax(logits, -1)
            action = torch.multinomial(logp.exp(), 1)
            actions[t] = action.squeeze(1).numpy()
            logps[t] = logp.gather(1, action).squeeze(1).numpy()
            values[t] = value.numpy()
            step_batch(self.states, self.rngs, actions[t], orders, self.table, rewards[t], dones[t])
            if self.args.plant > 0:
                env.plant_pairs(self.states, self.rngs, dones[t], self.planted, self.args.plant)
        gain, good = advantages(values, players, REWARD_SCALE * rewards, dones, self.args.lam)
        self.decisions += n * length
        flat = {
            "obs": obs,
            "masks": masks,
            "actions": actions,
            "logps": logps,
            "advantages": gain,
            "returns": gain + values,
        }
        return {k: torch.from_numpy(v[good]) for k, v in flat.items()}

    def evaluate(self) -> dict[str, object]:
        deals = self.args.eval_pairs
        return {
            "vs_heuristic": {
                n: rate(table_match(self.net, HEURISTIC, n, deals // n)) for n in (3, 4, 6)
            }
        }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--start", default="", help="a two-player agent to start from")
    p.add_argument("--sizes", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8])
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--envs", type=int, default=3072)
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--entropy-end", type=float, default=0.002)
    p.add_argument("--plant", type=float, default=0.2, help="rounds that start with a pair")
    p.add_argument("--anneal", type=float, default=2e8, help="decisions over which to anneal")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-pairs", type=int, default=4000)
    p.add_argument("--keep-every", type=int, default=200)
    ManyTrainer(p.parse_args()).train()


if __name__ == "__main__":
    main()
