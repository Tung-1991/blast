"""Deterministic bitboard solver for Block Blast.

This module is the non-negotiable rule engine: pure CPU, no neural nets. It
enumerates legal placements, every ordering of the three pieces, applies row/column
clears after each placement, and returns the best route. ML (Adaptive mode) may
*rank* the routes this module produces but may never bypass these rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from board_state import (
    BOARD_SIZE,
    FULL_BOARD,
    N_CELLS,
    Shape,
    bit_index,
    cell_bit,
    cell_name,
)

# Precomputed row / column masks for fast clear detection.
ROW_MASKS = [((0xFF) << (r * BOARD_SIZE)) for r in range(BOARD_SIZE)]
_COL_BASE = sum(1 << (r * BOARD_SIZE) for r in range(BOARD_SIZE))  # column 0
COL_MASKS = [(_COL_BASE << c) for c in range(BOARD_SIZE)]


def shape_base_bitboard(shape: Shape) -> int:
    """Bitboard of the shape with its bounding box anchored at (0, 0)."""
    bb = 0
    for r, c in shape.cells:
        bb |= cell_bit(r, c)
    return bb


def is_placement_legal(board: int, shape: Shape, row: int, col: int) -> bool:
    """True if ``shape`` fits at top-left ``(row, col)`` without overlap / overflow."""
    if row < 0 or col < 0:
        return False
    if row + shape.height > BOARD_SIZE or col + shape.width > BOARD_SIZE:
        return False
    placement = shape_base_bitboard(shape) << bit_index(row, col)
    return (board & placement) == 0


def placement_bitboard(shape: Shape, row: int, col: int) -> int:
    return shape_base_bitboard(shape) << bit_index(row, col)


def apply_shape(board: int, shape: Shape, row: int, col: int) -> int:
    """Place a shape (no clearing). Caller must ensure legality."""
    return board | placement_bitboard(shape, row, col)


@dataclass
class ClearInfo:
    rows: int = 0
    cols: int = 0
    cells_cleared: int = 0

    @property
    def total_lines(self) -> int:
        return self.rows + self.cols


def clear_completed_rows_and_columns(board: int) -> tuple[int, ClearInfo]:
    """Clear all full rows and columns simultaneously.

    A cell at a row/column intersection that is full in both is cleared once. The
    returned board is what the next move sees.
    """
    full_rows = [r for r in range(BOARD_SIZE) if board & ROW_MASKS[r] == ROW_MASKS[r]]
    full_cols = [c for c in range(BOARD_SIZE) if board & COL_MASKS[c] == COL_MASKS[c]]
    if not full_rows and not full_cols:
        return board, ClearInfo()

    clear_mask = 0
    for r in full_rows:
        clear_mask |= ROW_MASKS[r]
    for c in full_cols:
        clear_mask |= COL_MASKS[c]

    cells_cleared = bin(board & clear_mask).count("1")
    new_board = board & ~clear_mask
    return new_board, ClearInfo(rows=len(full_rows), cols=len(full_cols),
                                cells_cleared=cells_cleared)


def generate_legal_placements(board: int, shape: Shape) -> list[tuple[int, int, int]]:
    """All legal anchors for a shape: list of ``(row, col, placement_bitboard)``."""
    base = shape_base_bitboard(shape)
    out: list[tuple[int, int, int]] = []
    for row in range(BOARD_SIZE - shape.height + 1):
        for col in range(BOARD_SIZE - shape.width + 1):
            placement = base << bit_index(row, col)
            if (board & placement) == 0:
                out.append((row, col, placement))
    return out


def absolute_cells(shape: Shape, row: int, col: int) -> list[tuple[int, int]]:
    return [(row + dr, col + dc) for dr, dc in shape.cells]


@dataclass
class Move:
    piece_slot: str          # "left" | "middle" | "right"
    shape: Shape
    row: int
    col: int
    board_before: int
    board_after: int
    clear: ClearInfo

    @property
    def cells(self) -> list[tuple[int, int]]:
        return absolute_cells(self.shape, self.row, self.col)

    @property
    def placement_bitboard(self) -> int:
        return placement_bitboard(self.shape, self.row, self.col)

    def describe_cells(self) -> str:
        return ", ".join(cell_name(r, c) for r, c in sorted(self.cells))


@dataclass
class Route:
    moves: list[Move] = field(default_factory=list)
    full_three_piece_route: bool = False
    score: float = 0.0
    placed_count: int = 0
    total_pieces: int = 0
    note: str = ""

    @property
    def final_board(self) -> int:
        return self.moves[-1].board_after if self.moves else 0


# ---------------------------------------------------------------------------
# Core search
# ---------------------------------------------------------------------------

# Scorers let Exact (heuristic) and Adaptive (learned value) plug in different
# terminal-board evaluators without changing the rule engine.
TerminalScorer = Callable[[int], float]
ClearReward = Callable[[ClearInfo, int], float]   # (clear, combo_before) -> points


def _default_clear_reward(info: ClearInfo, combo: int) -> float:
    """Real Block Blast scoring: super-linear in simultaneous lines, multiplied by the
    combo streak. ``combo`` is the number of consecutive prior clearing placements. This
    makes the search value a 4-line nuke and consecutive clears far above nibbling."""
    from score_model import DEFAULT_SCORE, step_score
    points, _new_combo = step_score(combo, info.total_lines, 0, DEFAULT_SCORE)
    return points


@dataclass
class _Result:
    placed: int
    score: float
    moves: list[Move]


def solve_three_pieces(
    board: int,
    left: Optional[Shape],
    middle: Optional[Shape],
    right: Optional[Shape],
    terminal_scorer: TerminalScorer,
    clear_reward: ClearReward = _default_clear_reward,
    beam_width: Optional[int] = None,
    start_combo: int = 0,
) -> Route:
    """Find the best ordering + placements for the three current pieces.

    Maximizes (pieces placed, accumulated clear reward + terminal board value).
    Returns a full route when all present pieces fit, otherwise the best partial
    route, with ``note`` set to explain.

    ``beam_width`` bounds branching for responsiveness in the UI: at each node only
    the most promising ``beam_width`` children (by clears then openness) are
    expanded. Leave it ``None`` for an exhaustive, optimal search.
    """
    slots: dict[str, Shape] = {}
    for name, shape in (("left", left), ("middle", middle), ("right", right)):
        if shape is not None:
            slots[name] = shape
    total = len(slots)

    memo: dict[tuple[int, frozenset, int], _Result] = {}

    def search(cur_board: int, remaining: frozenset, combo: int) -> _Result:
        key = (cur_board, remaining, combo)
        cached = memo.get(key)
        if cached is not None:
            return cached

        # Build the children first so a beam can pre-rank them cheaply.
        children = []  # (prekey, move, cleared_board, next_remaining, new_combo, reward)
        for slot in remaining:
            shape = slots[slot]
            for row, col, placement in generate_legal_placements(cur_board, shape):
                cleared_board, info = clear_completed_rows_and_columns(
                    cur_board | placement)
                move = Move(
                    piece_slot=slot, shape=shape, row=row, col=col,
                    board_before=cur_board, board_after=cleared_board, clear=info,
                )
                new_combo = combo + 1 if info.total_lines > 0 else 0
                reward = clear_reward(info, combo)   # points earned by THIS placement
                openness = N_CELLS - bin(cleared_board).count("1")
                children.append(((info.total_lines, openness), move, cleared_board,
                                 remaining - {slot}, new_combo, reward))

        if beam_width is not None and len(children) > beam_width:
            children.sort(key=lambda ch: ch[0], reverse=True)
            children = children[:beam_width]

        best: Optional[_Result] = None
        for _prekey, move, cleared_board, next_remaining, new_combo, reward in children:
            sub = search(cleared_board, next_remaining, new_combo)
            cand = _Result(
                placed=1 + sub.placed,
                score=reward + sub.score,
                moves=[move] + sub.moves,
            )
            if best is None or (cand.placed, cand.score) > (best.placed, best.score):
                best = cand

        if best is None:
            # Leaf: nothing left to place (all placed) or stuck. Score the board.
            best = _Result(placed=0, score=terminal_scorer(cur_board), moves=[])

        memo[key] = best
        return best

    result = search(board, frozenset(slots.keys()), start_combo)
    full = result.placed == total and total > 0
    note = "" if full else (
        "No full route: 0 pieces placeable." if result.placed == 0
        else f"No full {total}-piece route exists. Best places {result.placed}."
    )
    return Route(
        moves=result.moves,
        full_three_piece_route=full,
        score=result.score,
        placed_count=result.placed,
        total_pieces=total,
        note=note,
    )
