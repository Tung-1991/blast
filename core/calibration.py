"""Calibration: where the board and the three piece slots are on screen.

Geometry only (pixels). Auto-detect is best-effort; when confidence is low the UI
opens the one-time calibration dialog so the user drags the boxes. Saved into
config/settings.json under "calibration".
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

from board_state import BOARD_SIZE


@dataclass
class Region:
    x: int
    y: int
    w: int
    h: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    def scaled(self, fx: float, fy: float) -> "Region":
        return Region(round(self.x * fx), round(self.y * fy),
                      round(self.w * fx), round(self.h * fy))


@dataclass
class Calibration:
    board: Region
    pieces: list[Region]          # exactly 3: left, middle, right
    screen_size: tuple[int, int]  # (width, height) the calibration was made at

    def cell_rect(self, row: int, col: int) -> Region:
        cw = self.board.w / BOARD_SIZE
        ch = self.board.h / BOARD_SIZE
        return Region(round(self.board.x + col * cw), round(self.board.y + row * ch),
                      round(cw), round(ch))

    def cell_center(self, row: int, col: int) -> tuple[int, int]:
        r = self.cell_rect(row, col)
        return (r.x + r.w // 2, r.y + r.h // 2)

    # -- (de)serialization -------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "board": asdict(self.board),
            "pieces": [asdict(p) for p in self.pieces],
            "screen_size": list(self.screen_size),
        }

    @staticmethod
    def from_dict(d: Optional[dict]) -> "Optional[Calibration]":
        if not d or not d.get("board") or not d.get("pieces"):
            return None
        board = Region(**d["board"])
        pieces = [Region(**p) for p in d["pieces"]]
        size = tuple(d.get("screen_size") or (0, 0))
        return Calibration(board=board, pieces=pieces, screen_size=size)

    def rescaled_to(self, width: int, height: int) -> "Calibration":
        """Proportionally rescale if LDPlayer resolution changed."""
        if not self.screen_size or self.screen_size == (width, height):
            return self
        fx = width / self.screen_size[0]
        fy = height / self.screen_size[1]
        return Calibration(
            board=self.board.scaled(fx, fy),
            pieces=[p.scaled(fx, fy) for p in self.pieces],
            screen_size=(width, height),
        )


def guess_calibration(width: int, height: int) -> tuple[Calibration, float]:
    """Best-effort default layout for a portrait Block Blast screen.

    Returns (calibration, confidence). Confidence is intentionally low so the UI
    prompts the user to confirm/adjust on first run.
    """
    board_w = round(width * 0.90)
    board_x = (width - board_w) // 2
    board_y = round(height * 0.28)
    board = Region(board_x, board_y, board_w, board_w)  # square

    tray_y = board_y + board_w + round(height * 0.04)
    tray_h = round(height * 0.16)
    slot_w = board_w // 3
    pieces = [Region(board_x + i * slot_w, tray_y, slot_w, tray_h) for i in range(3)]
    return Calibration(board=board, pieces=pieces, screen_size=(width, height)), 0.3
