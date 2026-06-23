"""Deterministic board evaluation for Exact mode.

Pure, fixed rules — no learned weights. The solver calls :meth:`Heuristic.board_value`
as its terminal scorer so it prefers placements that keep the board flexible and
survivable, not just ones that clear lines right now.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

from board_state import BOARD_SIZE, FULL_BOARD, N_CELLS, Shape, cell_bit
from solver import (
    COL_MASKS,
    ROW_MASKS,
    clear_completed_rows_and_columns,
    generate_legal_placements,
)

# Stress-shape set: if these still fit, the board stays survivable. Each entry is
# a representative orientation; we only need a flexibility signal, not every rotation.
_STRESS_MASKS = {
    "1x1": [[1]],
    "1x2": [[1, 1]],
    "1x3": [[1, 1, 1]],
    "1x4": [[1, 1, 1, 1]],
    "1x5": [[1, 1, 1, 1, 1]],
    "2x1": [[1], [1]],
    "3x1": [[1], [1], [1]],
    "5x1": [[1], [1], [1], [1], [1]],
    "2x2": [[1, 1], [1, 1]],
    "3x3": [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
    "L": [[1, 0], [1, 0], [1, 1]],
    "T": [[1, 1, 1], [0, 1, 0]],
    "S": [[0, 1, 1], [1, 1, 0]],
    "Z": [[1, 1, 0], [0, 1, 1]],
}
STRESS_SHAPES = {name: Shape.from_mask(m, source="stress")
                 for name, m in _STRESS_MASKS.items()}

# Weights tuned for "stay alive + keep room for big pieces". Flexibility dominates.
_FLEX_WEIGHT = {
    "1x1": 0.05, "1x2": 0.15, "1x3": 0.25, "1x4": 0.4, "1x5": 0.7,
    "2x1": 0.15, "3x1": 0.25, "5x1": 0.7,
    "2x2": 0.5, "3x3": 1.5, "L": 0.3, "T": 0.3, "S": 0.3, "Z": 0.3,
}


@dataclass
class HeuristicConfig:
    empty_bonus: float = 1.0
    flexibility: float = 1.0
    largest_region: float = 0.6
    big_room_3x3: float = 4.0
    long_room_1x5: float = 2.0
    isolated_hole_penalty: float = 6.0
    dead_corner_penalty: float = 3.0
    thin_channel_penalty: float = 1.5
    density_penalty: float = 18.0
    lookahead_weight: float = 0.4   # Mode 2 only: weight of the future-piece look-ahead
    near_line_bonus: float = 1.8    # reward rows/cols that are nearly full (combo setup)
    setup_cluster_bonus: float = 0.0  # reward near-full rows x cols (a piece nukes many)


def _empty_bitboard(board: int) -> int:
    return (~board) & FULL_BOARD


def _neighbors(idx: int):
    r, c = divmod(idx, BOARD_SIZE)
    if r > 0:
        yield idx - BOARD_SIZE
    if r < BOARD_SIZE - 1:
        yield idx + BOARD_SIZE
    if c > 0:
        yield idx - 1
    if c < BOARD_SIZE - 1:
        yield idx + 1


def largest_empty_region(board: int) -> int:
    empty = _empty_bitboard(board)
    seen = 0
    best = 0
    for start in range(N_CELLS):
        bit = 1 << start
        if not (empty & bit) or (seen & bit):
            continue
        stack = [start]
        seen |= bit
        size = 0
        while stack:
            idx = stack.pop()
            size += 1
            for nb in _neighbors(idx):
                nbit = 1 << nb
                if (empty & nbit) and not (seen & nbit):
                    seen |= nbit
                    stack.append(nb)
        best = max(best, size)
    return best


def count_isolated_holes(board: int) -> int:
    """Empty cells with no empty orthogonal neighbor (only a 1x1 fits)."""
    empty = _empty_bitboard(board)
    count = 0
    for idx in range(N_CELLS):
        if not (empty & (1 << idx)):
            continue
        if not any(empty & (1 << nb) for nb in _neighbors(idx)):
            count += 1
    return count


def count_dead_corners(board: int) -> int:
    corners = [(0, 0), (0, BOARD_SIZE - 1), (BOARD_SIZE - 1, 0),
               (BOARD_SIZE - 1, BOARD_SIZE - 1)]
    empty = _empty_bitboard(board)
    dead = 0
    for r, c in corners:
        idx = r * BOARD_SIZE + c
        if empty & (1 << idx):
            # corner empty but both its neighbors filled -> hard to use
            if not any(empty & (1 << nb) for nb in _neighbors(idx)):
                dead += 1
    return dead


def flexibility_scores(board: int) -> dict[str, int]:
    return {name: len(generate_legal_placements(board, shape))
            for name, shape in STRESS_SHAPES.items()}


class Heuristic:
    def __init__(self, config: HeuristicConfig | None = None):
        self.cfg = config or HeuristicConfig()

    def board_value(self, board: int) -> float:
        cfg = self.cfg
        empty_bb = _empty_bitboard(board)
        empty_count = bin(empty_bb).count("1")
        filled = N_CELLS - empty_count

        flex = flexibility_scores(board)
        flex_score = sum(_FLEX_WEIGHT[name] * n for name, n in flex.items())

        value = 0.0
        value += cfg.empty_bonus * empty_count
        value += cfg.flexibility * flex_score
        value += cfg.largest_region * largest_empty_region(board)
        value += cfg.big_room_3x3 * min(flex["3x3"], 4)
        value += cfg.long_room_1x5 * min(flex["1x5"] + flex["5x1"], 6)

        # Combo setup: reward rows/columns that are nearly full (6-7 of 8) so the bot
        # leaves the board "poised to clear" instead of scattering blocks. Full lines are
        # already cleared away, so this only sees lines worth completing.
        near = 0
        near_rows = near_cols = 0
        for r in range(BOARD_SIZE):
            f = bin(board & ROW_MASKS[r]).count("1")
            if f >= 6:
                near += f - 5
                near_rows += 1
        for c in range(BOARD_SIZE):
            f = bin(board & COL_MASKS[c]).count("1")
            if f >= 6:
                near += f - 5
                near_cols += 1
        value += cfg.near_line_bonus * near
        # Nuke setup: when several rows AND columns are both near-full, a single well-placed
        # piece can complete many at once (a big simultaneous clear). Reward that crossing.
        value += cfg.setup_cluster_bonus * (near_rows * near_cols)

        value -= cfg.isolated_hole_penalty * count_isolated_holes(board)
        value -= cfg.dead_corner_penalty * count_dead_corners(board)

        # Danger ramps up sharply as the board fills.
        density = filled / N_CELLS
        value -= cfg.density_penalty * (density ** 3)

        # If a 3x3 no longer fits at all, the board is getting fragile.
        if flex["3x3"] == 0:
            value -= cfg.thin_channel_penalty * 4
        return value

    def _cheap_value(self, board: int) -> float:
        """Fast board score for inner lookahead nodes (no flexibility scan)."""
        empty = bin(_empty_bitboard(board)).count("1")
        return (empty
                + 0.5 * largest_empty_region(board)
                - 5.0 * count_isolated_holes(board))

    def deep_value(self, board: int) -> float:
        """Mode 2 terminal score: board_value PLUS one ply of look-ahead over a set
        of *assumed* hard next pieces. Rewards boards where, even if a nasty piece
        (3x3, 1x5, ...) shows up next turn, there is still a good place for it. No
        data needed — it just covers the worst cases instead of knowing real odds.
        """
        base = self.board_value(board)
        # When the board is still wide open there is no future-piece danger, so skip
        # the expensive look-ahead (also keeps early-game solves snappy).
        if bin(_empty_bitboard(board)).count("1") >= 40:
            return base
        futures = []
        for shape in _LOOKAHEAD_SHAPES:
            placements = generate_legal_placements(board, shape)
            if not placements:
                # A hard piece would have nowhere to go -> dangerous board.
                futures.append(-40.0)
                continue
            best = max(
                self._cheap_value(
                    clear_completed_rows_and_columns(board | pb)[0])
                for _r, _c, pb in placements
            )
            futures.append(best)
        future = sum(futures) / len(futures)
        return base + self.cfg.lookahead_weight * future


# Hard pieces the look-ahead worries about (one orientation each is enough).
_LOOKAHEAD_SHAPES = [STRESS_SHAPES[n] for n in ("3x3", "1x5", "5x1", "2x2", "L", "T", "S")]


# Two strategy presets. Both look ahead; they differ only in what they value.
DEFENSIVE_CONFIG = HeuristicConfig(
    empty_bonus=1.2, flexibility=1.4, largest_region=1.0,
    big_room_3x3=5.0, long_room_1x5=2.6,
    isolated_hole_penalty=8.0, dead_corner_penalty=4.0, thin_channel_penalty=2.2,
    density_penalty=28.0,        # strongly avoid filling up -> survive longer
    lookahead_weight=0.6,        # cautious about the next turn
    near_line_bonus=0.8,         # don't chase combos at the cost of safety
)

AGGRESSIVE_CONFIG = HeuristicConfig(
    empty_bonus=0.8, flexibility=0.9, largest_region=0.6,
    big_room_3x3=3.0, long_room_1x5=1.5,
    isolated_hole_penalty=5.0, dead_corner_penalty=2.0, thin_channel_penalty=1.0,
    density_penalty=10.0,        # tolerate a denser board to pack + set up combos
    lookahead_weight=0.3,
    near_line_bonus=3.6,         # aggressively complete rows/cols for big clears
    setup_cluster_bonus=1.0,     # reward near-full rows x cols (poised for a big nuke)
)


def blend_config(t: float) -> HeuristicConfig:
    """Interpolate between defensive (t=0) and aggressive (t=1) — the strategy slider."""
    t = max(0.0, min(1.0, t))
    vals = {}
    for f in fields(HeuristicConfig):
        d = getattr(DEFENSIVE_CONFIG, f.name)
        a = getattr(AGGRESSIVE_CONFIG, f.name)
        vals[f.name] = d + (a - d) * t
    return HeuristicConfig(**vals)
