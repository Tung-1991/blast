"""Board + piece representations for the Block Blast assistant.

The board is an 8x8 grid. Internally the solver uses a 64-bit integer bitboard
where bit ``row * 8 + col`` is set when the cell is filled (row 0 = top, col 0 =
left). Shapes are stored as a normalized, trimmed set of filled cells so the same
representation works for vision output, the shape library, and user edits.

Nothing here rotates pieces — Block Blast never rotates, so every orientation is
just a different shape mask.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

BOARD_SIZE = 8
N_CELLS = BOARD_SIZE * BOARD_SIZE
FULL_BOARD = (1 << N_CELLS) - 1

EMPTY = 0
FILLED = 1
UNCERTAIN = -1


def bit_index(row: int, col: int) -> int:
    return row * BOARD_SIZE + col


def cell_bit(row: int, col: int) -> int:
    return 1 << bit_index(row, col)


@dataclass(frozen=True)
class Shape:
    """A normalized, trimmed piece mask.

    ``cells`` is a sorted tuple of ``(row, col)`` offsets with the top-left of the
    bounding box at ``(0, 0)``. ``source`` records where the shape came from so the
    UI / logger can distinguish vision guesses from user corrections.
    """

    cells: tuple[tuple[int, int], ...]
    width: int
    height: int
    source: str = "unknown"
    name: str | None = None

    @property
    def cell_count(self) -> int:
        return len(self.cells)

    def to_matrix(self) -> list[list[int]]:
        m = [[0] * self.width for _ in range(self.height)]
        for r, c in self.cells:
            m[r][c] = 1
        return m

    def normalized_key(self) -> tuple[tuple[int, int], ...]:
        """Identity used to dedupe / match shapes regardless of source/name."""
        return self.cells

    @staticmethod
    def from_mask(mask: Sequence[Sequence[int]], source: str = "unknown",
                  name: str | None = None) -> "Shape | None":
        """Build a trimmed, normalized shape from an arbitrary 2D mask.

        Returns ``None`` if the mask has no filled cells (empty piece slot).
        """
        filled = [
            (r, c)
            for r, row in enumerate(mask)
            for c, v in enumerate(row)
            if v
        ]
        if not filled:
            return None
        return Shape.from_cells(filled, source=source, name=name)

    @staticmethod
    def from_cells(cells: Iterable[tuple[int, int]], source: str = "unknown",
                   name: str | None = None) -> "Shape":
        pts = list(cells)
        if not pts:
            raise ValueError("Shape must have at least one cell")
        min_r = min(r for r, _ in pts)
        min_c = min(c for _, c in pts)
        norm = sorted((r - min_r, c - min_c) for r, c in pts)
        height = max(r for r, _ in norm) + 1
        width = max(c for _, c in norm) + 1
        return Shape(cells=tuple(norm), width=width, height=height,
                     source=source, name=name)


@dataclass
class BoardState:
    """An 8x8 occupancy grid with optional uncertainty.

    ``cells[r][c]`` is 0 (empty), 1 (filled) or -1 (uncertain). ``confidence`` is
    the vision confidence for the whole board (1.0 for user-edited / synthetic
    boards).
    """

    cells: list[list[int]] = field(
        default_factory=lambda: [[EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    )
    confidence: float = 1.0

    @staticmethod
    def empty() -> "BoardState":
        return BoardState()

    @staticmethod
    def from_bitboard(bb: int, confidence: float = 1.0) -> "BoardState":
        cells = [[EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if bb & cell_bit(r, c):
                    cells[r][c] = FILLED
        return BoardState(cells=cells, confidence=confidence)

    def to_bitboard(self, uncertain_as_filled: bool = False) -> int:
        """Convert to a 64-bit board. Uncertain cells default to empty so the
        solver never assumes blocked space it isn't sure about (configurable)."""
        bb = 0
        fill_uncertain = FILLED if uncertain_as_filled else EMPTY
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                v = self.cells[r][c]
                if v == FILLED or (v == UNCERTAIN and uncertain_as_filled):
                    bb |= cell_bit(r, c)
                elif v == UNCERTAIN and fill_uncertain == FILLED:
                    bb |= cell_bit(r, c)
        return bb

    @property
    def filled_count(self) -> int:
        return sum(1 for row in self.cells for v in row if v == FILLED)

    @property
    def uncertain_count(self) -> int:
        return sum(1 for row in self.cells for v in row if v == UNCERTAIN)

    def is_fully_certain(self) -> bool:
        return self.uncertain_count == 0

    def render(self) -> str:
        """ASCII radar used in tests / debug. Columns A-H, rows 1-8."""
        glyph = {EMPTY: "·", FILLED: "■", UNCERTAIN: "?"}
        header = "    " + " ".join("ABCDEFGH")
        lines = [header]
        for r in range(BOARD_SIZE):
            row = " ".join(glyph[self.cells[r][c]] for c in range(BOARD_SIZE))
            lines.append(f"{r + 1:<3} {row}")
        return "\n".join(lines)


def cell_name(row: int, col: int) -> str:
    """Human label like 'B3' (col letter A-H, row number 1-8)."""
    return f"{chr(ord('A') + col)}{row + 1}"
