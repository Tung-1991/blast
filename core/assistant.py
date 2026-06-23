"""AssistantController — the brain the UI talks to.

Holds the current board + three pieces, runs the solver, and keeps a hard line
between *Scan* (touches ADB/vision and overwrites mapping) and *Refresh* (re-solves
the current, possibly user-edited, mapping with no capture). User edits are the
absolute source of truth for the solver.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol

from board_state import BOARD_SIZE, BoardState, EMPTY, FILLED, UNCERTAIN, Shape
from heuristic import Heuristic, blend_config
from solver import Route, solve_three_pieces
from vision_base import VisionResult

SLOTS = ("left", "middle", "right")

# Strategy slider labels (0.0 defensive -> 1.0 aggressive), 5 levels.
STRATEGY_LEVELS = ["Phòng thủ", "Thiên thủ", "Cân bằng", "Thiên điểm", "Điểm cao"]


def strategy_label(t: float) -> str:
    return STRATEGY_LEVELS[min(len(STRATEGY_LEVELS) - 1, max(0, round(t * 4)))]


def strategy_from_board(board: int) -> float:
    """Auto-balance: open board -> aggressive (combo); full board -> defensive (survive).

    This is how strong players actually play — push combos while there is room, then
    pull back to stay alive as the board fills. Returns 0.0 (defensive)..1.0 (aggressive).
    """
    filled = bin(board).count("1")
    frac = filled / 64.0
    # frac <= 0.30 -> 1.0 (aggressive) ; frac >= 0.62 -> 0.0 (defensive) ; linear between.
    return max(0.0, min(1.0, (0.62 - frac) / (0.62 - 0.30)))


class Scanner(Protocol):
    """Anything that can produce a VisionResult (live ADB scanner, or a test stub)."""
    def scan(self) -> VisionResult: ...


@dataclass
class SolveOutcome:
    route: Route
    effective_mode: str    # "defensive" | "aggressive" | "adaptive" (after fallback)
    note: str = ""


@dataclass
class AssistantController:
    scanner: Optional[Scanner] = None
    adaptive: Optional[object] = None      # AdaptiveEvaluator | None
    logger: Optional[object] = None
    strategy: float = 0.75      # 0.0 = phòng thủ ... 1.0 = điểm cao (manual slider)
    auto_strategy: bool = True  # auto-balance combo vs survival by board fullness
    use_ml: bool = False        # "Mode xịn": use the trained model when available
    beam_width: Optional[int] = 16

    board: BoardState = field(default_factory=BoardState.empty)
    pieces: list[Optional[Shape]] = field(default_factory=lambda: [None, None, None])
    last_confidence: float = 1.0
    last_screen_state: str = "unknown"
    board_region: Optional[tuple] = None    # (x,y,w,h) of last scanned board (for drag)
    piece_regions: Optional[list] = None    # per-slot tray box (for drag source)
    last_score: Optional[int] = None        # OCR'd on-screen score from the last scan
    user_corrected: bool = False
    adb_calls: int = 0                      # incremented only by scan()

    # -- Scan: the ONLY path that touches ADB / vision --------------------
    def peek(self) -> VisionResult:
        """Capture + recognize WITHOUT overwriting the current mapping.

        Auto uses this to check for a new round without wiping the user's manual
        edits mid-round."""
        if self.scanner is None:
            raise RuntimeError("No scanner configured (ADB/vision unavailable).")
        self.adb_calls += 1
        return self.scanner.scan()

    def commit(self, vr: VisionResult) -> None:
        """Overwrite the current mapping with a scan result (loses manual edits)."""
        self.board = vr.board
        self.pieces = list(vr.pieces)[:3] + [None] * (3 - len(vr.pieces))
        self.last_confidence = vr.confidence
        self.last_screen_state = vr.screen_state
        self.board_region = vr.board_region
        self.piece_regions = vr.piece_regions
        if vr.score is not None:
            self.last_score = vr.score
        self.user_corrected = False

    def scan(self) -> VisionResult:
        vr = self.peek()
        self.commit(vr)
        return vr

    # -- User edits (absolute truth) --------------------------------------
    def toggle_cell(self, row: int, col: int) -> int:
        """Cycle a board cell empty -> filled -> empty (uncertain resolves to filled)."""
        cur = self.board.cells[row][col]
        nxt = FILLED if cur in (EMPTY, UNCERTAIN) else EMPTY
        self.board.cells[row][col] = nxt
        self.user_corrected = True
        return nxt

    def set_cell(self, row: int, col: int, value: int) -> None:
        self.board.cells[row][col] = value
        self.user_corrected = True

    def set_piece(self, slot_index: int, mask) -> None:
        self.pieces[slot_index] = Shape.from_mask(mask, source="user")
        self.user_corrected = True

    # -- Solve: never touches ADB -----------------------------------------
    def compute_route(self) -> SolveOutcome:
        board_bb = self.board.to_bitboard()
        left, middle, right = (self.pieces + [None, None, None])[:3]

        # Pick the terminal scorer, falling back cleanly.
        note_extra = ""
        if self.use_ml and self.adaptive is not None and getattr(self.adaptive, "ready", False):
            effective_mode = "Mode xịn (ML)"
            scorer = self.adaptive.board_value
        else:
            if self.auto_strategy:
                strat = strategy_from_board(board_bb)
                effective_mode = f"CPU · Tự động ({strategy_label(strat)})"
            else:
                strat = self.strategy
                effective_mode = f"CPU · {strategy_label(strat)}"
            scorer = Heuristic(blend_config(strat)).deep_value
            if self.use_ml:
                note_extra = "Mode xịn chưa có model (cần chơi log + Train) — tạm dùng CPU."

        route = solve_three_pieces(
            board_bb, left, middle, right, scorer, beam_width=self.beam_width,
        )

        # Adaptive may re-rank the candidate routes the exact solver produced.
        if effective_mode == "adaptive" and hasattr(self.adaptive, "refine_route"):
            route = self.adaptive.refine_route(board_bb, left, middle, right, route)

        # The UI renders the full/partial route state itself; only surface the
        # adaptive-fallback note here (avoids duplicate English text).
        note = note_extra
        return SolveOutcome(route=route, effective_mode=effective_mode, note=note)

    # Refresh is just a solve from current state — explicitly no capture.
    def refresh(self) -> SolveOutcome:
        return self.compute_route()

    # -- Logging -----------------------------------------------------------
    def log_round(self, outcome: SolveOutcome) -> None:
        if self.logger is None:
            return
        pieces_json = [p.to_matrix() if p else None for p in self.pieces]
        route_json = _route_to_json(outcome.route)
        # Death label: pieces are present + confidently read, but none can be placed.
        n_present = sum(1 for p in self.pieces if p is not None)
        survived = not (outcome.route.placed_count == 0 and n_present >= 1
                        and self.last_confidence >= 0.6)
        self.logger.log_current(
            mode=outcome.effective_mode,
            board=[row[:] for row in self.board.cells],
            pieces=pieces_json,
            route=route_json,
            clears=sum(m.clear.total_lines for m in outcome.route.moves),
            score=self.last_score,
            survived=survived,
            confidence=self.last_confidence,
            user_corrected=self.user_corrected,
            verified=self.user_corrected or self.last_confidence >= 0.85,
        )


def _route_to_json(route: Route) -> dict:
    return {
        "full": route.full_three_piece_route,
        "placed": route.placed_count,
        "score": route.score,
        "moves": [
            {"slot": m.piece_slot, "row": m.row, "col": m.col,
             "cells": m.cells, "rows": m.clear.rows, "cols": m.clear.cols}
            for m in route.moves
        ],
    }
