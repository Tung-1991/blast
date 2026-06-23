"""Self-play simulator + benchmark — the objective measuring stick for tuning.

Because the logs have no outcome labels (score was never recorded), we can't rank policies
by real results yet. So we roll full games: draw triplets from a piece distribution (sampled
from the real logs for realism), let a policy place them via the existing rule engine, and
score with :mod:`score_model`. This gives label-free metrics — avg score, survival length,
clears histogram, big-combo rate — to compare Defensive / Aggressive / Auto and to tune them.

Pure CPU, deterministic per seed, no ADB/Qt. Reuses the rule engine and solver unchanged.
"""
from __future__ import annotations

import json
import os
import random
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional

from board_state import BOARD_SIZE, Shape
from logger import DEFAULT_DB_PATH
from score_model import DEFAULT_SCORE, ScoreConfig, step_score
from solver import solve_three_pieces

# A policy picks the terminal scorer for the current board (lets Auto vary by fullness).
ScorerFor = Callable[[int], Callable[[int], float]]
Sampler = Callable[[random.Random], Shape]


def board_from_cells(cells_2d) -> int:
    """8x8 of {0,1,-1} -> bitboard. Uncertain (-1) counts as empty."""
    bb = 0
    for r, row in enumerate(cells_2d):
        for c, v in enumerate(row):
            if v == 1:
                bb |= 1 << (r * BOARD_SIZE + c)
    return bb


# -- piece + board sources --------------------------------------------------
def make_sampler(shapes: list[Shape], weights: Optional[list[float]] = None) -> Sampler:
    if weights is None:
        return lambda rng: rng.choice(shapes)
    total = float(sum(weights))
    cum, acc = [], 0.0
    for w in weights:
        acc += w / total
        cum.append(acc)

    def sample(rng: random.Random) -> Shape:
        x = rng.random()
        for s, c in zip(shapes, cum):
            if x <= c:
                return s
        return shapes[-1]
    return sample


def sampler_from_logs(db_path: str = DEFAULT_DB_PATH) -> Sampler:
    """Weight shapes by how often they actually appeared in the user's games."""
    counts: dict[tuple, int] = {}
    shapes: dict[tuple, Shape] = {}
    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        for (pj,) in conn.execute("SELECT pieces_json FROM rounds WHERE pieces_json IS NOT NULL"):
            for mat in json.loads(pj):
                if not mat:
                    continue
                sh = Shape.from_mask(mat, source="log")
                key = tuple(sh.cells)
                counts[key] = counts.get(key, 0) + 1
                shapes.setdefault(key, sh)
        conn.close()
    if not shapes:                       # fallback: uniform over the library
        from shape_library import ShapeLibrary
        return make_sampler(ShapeLibrary.load().shapes())
    keys = list(shapes)
    return make_sampler([shapes[k] for k in keys], [float(counts[k]) for k in keys])


def seed_boards_from_logs(db_path: str = DEFAULT_DB_PATH, limit: int = 200) -> list[int]:
    out: list[int] = []
    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        for (bj,) in conn.execute(
                "SELECT board_json FROM rounds WHERE board_json IS NOT NULL "
                "ORDER BY id DESC LIMIT ?", (limit,)):
            out.append(board_from_cells(json.loads(bj)))
        conn.close()
    return out


# -- rollout ----------------------------------------------------------------
@dataclass
class GameResult:
    score: float
    rounds: int
    pieces_placed: int
    clears_hist: Counter = field(default_factory=Counter)
    big_clears: int = 0          # placements clearing >= 4 lines
    died: bool = False
    max_combo: int = 0           # longest streak of consecutive clearing placements


def play_game(scorer_for: ScorerFor, sampler: Sampler, rng: random.Random,
              seed_board: int = 0, score_cfg: ScoreConfig = DEFAULT_SCORE,
              clear_reward=None, beam_width: Optional[int] = 16,
              max_rounds: int = 400) -> GameResult:
    board, combo = seed_board, 0
    total, placed, big, max_combo = 0.0, 0, 0, 0
    hist: Counter = Counter()
    kw = {} if clear_reward is None else {"clear_reward": clear_reward}

    rounds = 0
    while rounds < max_rounds:
        triplet = [sampler(rng) for _ in range(3)]
        route = solve_three_pieces(board, triplet[0], triplet[1], triplet[2],
                                   scorer_for(board), beam_width=beam_width,
                                   start_combo=combo, **kw)
        for m in route.moves:
            lines = m.clear.total_lines
            pts, combo = step_score(combo, lines, len(m.shape.cells), score_cfg)
            total += pts
            hist[lines] += 1
            placed += 1
            max_combo = max(max_combo, combo)
            if lines >= 4:
                big += 1
            board = m.board_after
        rounds += 1
        if not route.full_three_piece_route:      # a piece had nowhere to go -> dead
            return GameResult(total, rounds, placed, hist, big, True, max_combo)
    return GameResult(total, rounds, placed, hist, big, False, max_combo)


@dataclass
class PolicyStats:
    name: str
    games: int
    avg_score: float
    avg_pieces: float
    death_rate: float
    big_clear_rate: float        # big clears per 100 placements
    clears_hist: Counter
    avg_max_combo: float = 0.0


def evaluate_policy(name: str, scorer_for: ScorerFor, sampler: Sampler,
                    seeds: list[int], seed_boards: list[int],
                    score_cfg: ScoreConfig = DEFAULT_SCORE,
                    clear_reward=None, beam_width: Optional[int] = 16,
                    max_rounds: int = 400) -> PolicyStats:
    results: list[GameResult] = []
    boards = seed_boards or [0]
    for s in seeds:
        sb = boards[s % len(boards)]
        results.append(play_game(scorer_for, sampler, random.Random(s), seed_board=sb,
                                  score_cfg=score_cfg, clear_reward=clear_reward,
                                  beam_width=beam_width, max_rounds=max_rounds))
    n = len(results)
    hist: Counter = Counter()
    for r in results:
        hist.update(r.clears_hist)
    placed = sum(r.pieces_placed for r in results) or 1
    return PolicyStats(
        name=name, games=n,
        avg_score=sum(r.score for r in results) / n,
        avg_pieces=sum(r.pieces_placed for r in results) / n,
        death_rate=sum(1 for r in results if r.died) / n,
        big_clear_rate=100.0 * sum(r.big_clears for r in results) / placed,
        clears_hist=hist,
        avg_max_combo=sum(r.max_combo for r in results) / n,
    )


def print_table(stats: list[PolicyStats]) -> None:
    print(f"{'policy':<26}{'avg_score':>11}{'avg_pieces':>11}{'death%':>8}"
          f"{'big/100':>9}{'maxcombo':>9}   clears[0..4+]")
    for s in stats:
        h = s.clears_hist
        tot = sum(h.values()) or 1
        dist = " ".join(f"{100*sum(v for k,v in h.items() if (k==i if i<4 else k>=4))/tot:4.0f}"
                        for i in range(5))
        print(f"{s.name:<26}{s.avg_score:>11.0f}{s.avg_pieces:>11.1f}"
              f"{100*s.death_rate:>7.0f}%{s.big_clear_rate:>9.1f}{s.avg_max_combo:>9.1f}   {dist}")


def baseline_policies(scorer_kind: str = "board_value") -> dict:
    """Current engine presets, as ScorerFor callables (for A/B baselines).

    ``board_value`` (default) is ~3.5x faster than ``deep_value`` and reflects the same
    config weights we tune — use it for search; validate the winner with ``deep_value``.
    """
    from assistant import strategy_from_board
    from heuristic import Heuristic, blend_config

    def pick(h):
        return h.deep_value if scorer_kind == "deep_value" else h.board_value

    def fixed(t):
        fn = pick(Heuristic(blend_config(t)))
        return lambda board: fn

    cache: dict = {}

    def auto(board):
        t = round(strategy_from_board(board), 2)
        if t not in cache:
            cache[t] = pick(Heuristic(blend_config(t)))
        return cache[t]

    return {
        "Defensive (t=0)": fixed(0.0),
        "Aggressive (t=1)": fixed(1.0),
        "Auto": auto,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--max-rounds", type=int, default=300)
    ap.add_argument("--beam", type=int, default=16)
    args = ap.parse_args()

    sampler = sampler_from_logs()
    seed_boards = [0] * 6 + seed_boards_from_logs(limit=64)   # mostly empty + real positions
    seeds = list(range(args.games))
    stats = [evaluate_policy(n, sf, sampler, seeds, seed_boards,
                             beam_width=args.beam, max_rounds=args.max_rounds)
             for n, sf in baseline_policies().items()]
    print_table(stats)
