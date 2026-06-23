"""Auto-play drag controller — executes a solved Route by dragging pieces in the game
via ADB. Used ONLY when the user enables "Tự chơi". The CPU solver still decides the
moves; this just performs them, verifies each, and self-calibrates the drop offset.

Geometry: the board is a fixed 8x8 inside `board_region` (px), the tray pieces sit at
`piece_regions` (px). The only unknown is the game's "lift" — how far the held piece sits
from the finger. We learn it automatically: after a clean placement, compare where the
piece actually landed vs where we aimed, and nudge the lift (EMA).
"""
from __future__ import annotations

from typing import Callable, Optional

from board_state import BOARD_SIZE, FILLED

SLOT_INDEX = {"left": 0, "middle": 1, "right": 2}


def _filled_set(cells) -> set:
    return {(r, c) for r in range(len(cells)) for c in range(len(cells[r]))
            if cells[r][c] == FILLED}


class DragController:
    def __init__(self, swipe_fn: Callable, lift=(0.0, 0.0),
                 save_lift: Optional[Callable] = None,
                 settle_s: float = 0.7, drag_ms: int = 850, max_retry: int = 3):
        self.swipe = swipe_fn                 # (x1,y1,x2,y2,dur_ms) -> None
        self.lift = [float(lift[0]), float(lift[1])]   # finger = target + lift
        self.save_lift = save_lift
        self.settle_s = settle_s              # wait for placement/clear animation
        self.drag_ms = drag_ms                # base drag time (scales with distance)
        self.max_retry = max_retry

    # -- geometry ----------------------------------------------------------
    @staticmethod
    def cell_center(board_region, r, c):
        bx, by, bw, bh = board_region
        return (bx + (c + 0.5) * bw / BOARD_SIZE, by + (r + 0.5) * bh / BOARD_SIZE)

    @classmethod
    def footprint_centroid(cls, board_region, cells):
        pts = [cls.cell_center(board_region, r, c) for r, c in cells]
        return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))

    @staticmethod
    def piece_src(piece_regions, slot_index):
        x, y, w, h = piece_regions[slot_index]
        return (x + w / 2.0, y + h / 2.0)

    def finger_dst(self, board_region, cells):
        tx, ty = self.footprint_centroid(board_region, cells)
        return (tx + self.lift[0], ty + self.lift[1])

    # -- drag + self-correction -------------------------------------------
    def _drag_move(self, board_region, piece_regions, move):
        slot = SLOT_INDEX[move.piece_slot]
        sx, sy = self.piece_src(piece_regions, slot)
        dx, dy = self.finger_dst(board_region, move.cells)
        # ONE slow continuous swipe = a real drag (a fast swipe reads as a fling and the
        # piece never gets lifted). Scale duration with distance so long drags stay slow.
        dist = ((dx - sx) ** 2 + (dy - sy) ** 2) ** 0.5
        dur = int(max(self.drag_ms, dist * 1.2))      # ~1.2 ms/px, floor = base drag_ms
        self.swipe(sx, sy, dx, dy, dur)

    def _correct_lift(self, board_region, intended_cells, actual_cells, alpha=0.5):
        it = self.footprint_centroid(board_region, intended_cells)
        ac = self.footprint_centroid(board_region, actual_cells)
        self.lift[0] -= alpha * (ac[0] - it[0])
        self.lift[1] -= alpha * (ac[1] - it[1])
        if self.save_lift:
            self.save_lift(tuple(self.lift))

    # -- orchestration -----------------------------------------------------
    def play_route(self, route, vr0, peek: Callable, sleep: Callable) -> tuple:
        """Drag ①②③ in order, verifying each before the next. Returns (status, reason).

        status: "done" (all placed) | "stopped". A misplacement or an unstable/no_board
        re-scan stops immediately (we never compound onto a wrong board) and, on a clean
        misplace, the lift is corrected so the next round is better.
        ``peek()`` returns a fresh VisionResult; ``sleep(seconds)`` waits for animations.
        """
        board_region = vr0.board_region
        piece_regions = list(vr0.piece_regions or [])
        prev_filled = _filled_set(vr0.board.cells)

        # Uncalibrated? Seed the lift to ~1 cell (the held piece renders ~1 cell above the
        # finger in Block Blast), so the very first drag lands close; self-correction then
        # refines it. We DON'T mark it calibrated, so it keeps tuning.
        if board_region and abs(self.lift[0]) < 1e-6 and abs(self.lift[1]) < 1e-6:
            self.lift[1] = board_region[3] / BOARD_SIZE

        for i, move in enumerate(route.moves):
            slot = SLOT_INDEX.get(move.piece_slot)
            if slot is None or slot >= len(piece_regions) or piece_regions[slot] is None:
                return ("stopped", f"piece slot '{move.piece_slot}' not found")

            placed_ok = False
            for _attempt in range(self.max_retry):
                self._drag_move(board_region, piece_regions, move)
                sleep(self.settle_s)
                vr = peek()
                if vr.screen_state == "no_board":
                    return ("stopped", "no_board (ad/menu) — chuyển Manual")
                if vr.board_region is None:
                    return ("stopped", "mất bàn cờ — chuyển Manual")
                board_region = vr.board_region
                piece_regions = list(vr.piece_regions or piece_regions)

                # Did the piece leave its tray slot? (primary placed signal)
                slot_now = piece_regions[slot] if slot < len(piece_regions) else None
                now_filled = _filled_set(vr.board.cells)
                newly = now_filled - prev_filled

                if move.clear.total_lines == 0:
                    # Clean placement: the exact cells should now be filled.
                    if newly == set(move.cells):
                        placed_ok = True
                    elif slot_now is None and len(newly) == len(move.cells):
                        # Landed but slightly off -> correct lift, then stop (board now
                        # differs from the plan; don't compound).
                        self._correct_lift(board_region, move.cells, list(newly))
                        return ("stopped", "đặt lệch ô — đã tự chỉnh, Scan lại")
                else:
                    # A clear was expected -> can't check exact cells post-clear; trust
                    # that the piece left the tray.
                    placed_ok = slot_now is None

                if placed_ok:
                    prev_filled = now_filled
                    break
                # else: piece still in tray (drag missed) -> retry the same move

            if not placed_ok:
                return ("stopped", f"kéo block {i + 1} lỗi sau {self.max_retry} lần — Manual")

        return ("done", "")
