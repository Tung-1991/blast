"""Piece-recognition tests: render synthetic piece crops (coloured cells with bevel
gaps on a contrasting background, like the real game) and assert the library-anchored
recognizer reads the correct shape — including the solid 3x3 that used to misread."""
import numpy as np

from board_state import Shape
from shape_library import ShapeLibrary
from vision_base import VisionConfig, recognize_pieces

LIB = ShapeLibrary.load()
CFG = VisionConfig()
UNIT = 44
PAD = 16


def render(mask):
    """Draw a shape mask as filled cells (with a gap border) on a dark background."""
    rows, cols = len(mask), len(mask[0])
    img = np.full((rows * UNIT + 2 * PAD, cols * UNIT + 2 * PAD, 3), 30, np.uint8)
    gap = 5
    for r in range(rows):
        for c in range(cols):
            if mask[r][c]:
                y = PAD + r * UNIT + gap
                x = PAD + c * UNIT + gap
                img[y:y + UNIT - 2 * gap, x:x + UNIT - 2 * gap] = (60, 180, 230)
    return img


def _read_one(mask):
    shape = recognize_pieces([render(mask)], CFG, LIB)[0]
    return shape.to_matrix() if shape else None


def test_solid_3x3_reads_3x3():
    assert _read_one([[1, 1, 1], [1, 1, 1], [1, 1, 1]]) == [[1, 1, 1], [1, 1, 1], [1, 1, 1]]


def test_2x3_not_confused_with_3x3():
    assert _read_one([[1, 1, 1], [1, 1, 1]]) == [[1, 1, 1], [1, 1, 1]]


def test_diagonal3_reads_diagonal():
    m = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    assert _read_one(m) == m


def test_single_cell_reads_1x1():
    assert _read_one([[1]]) == [[1]]


def test_line_1x5():
    assert _read_one([[1, 1, 1, 1, 1]]) == [[1, 1, 1, 1, 1]]


def test_L_and_T_shapes():
    assert _read_one([[1, 0], [1, 0], [1, 1]]) == [[1, 0], [1, 0], [1, 1]]
    assert _read_one([[1, 1, 1], [0, 1, 0]]) == [[1, 1, 1], [0, 1, 0]]


def test_empty_slot_is_none():
    blank = np.full((120, 120, 3), 30, np.uint8)
    assert recognize_pieces([blank], CFG, LIB)[0] is None


def render_adjacent(mask):
    """Cells drawn edge-to-edge (no gap) like the real game's beveled blocks — the case
    that fooled the old pitch estimator into doubling/halving the cell count."""
    rows, cols = len(mask), len(mask[0])
    img = np.full((rows * UNIT + 2 * PAD, cols * UNIT + 2 * PAD, 3), 30, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if mask[r][c]:
                y, x = PAD + r * UNIT, PAD + c * UNIT
                img[y:y + UNIT, x:x + UNIT] = (60, 180, 230)
                img[y + 3:y + UNIT - 3, x + 3:x + UNIT - 3] = (90, 200, 245)  # inner bevel
    return img


def test_adjacent_blocks_share_unit_no_collapse():
    # The real-game scenario that broke: a thin 1x5 shares the cell-pitch with squares.
    # The 1x5 must NOT collapse to 1x4 nor inflate; squares must stay correct.
    crops = [render_adjacent([[1, 1, 1, 1, 1]]),                        # 1x5
             render_adjacent([[1, 1, 1], [0, 0, 1], [0, 0, 1]]),        # J (5 cells)
             render_adjacent([[1, 1, 1], [0, 0, 1]])]                   # L (4 cells)
    out = recognize_pieces(crops, CFG, LIB)
    mats = [m.to_matrix() if m else None for m in out]
    assert mats[0] == [[1, 1, 1, 1, 1]]
    assert mats[1] == [[1, 1, 1], [0, 0, 1], [0, 0, 1]]
    assert mats[2] == [[1, 1, 1], [0, 0, 1]]


def _read_adjacent(mask):
    return recognize_pieces([render_adjacent(mask)], CFG, LIB)[0].to_matrix()


def test_long_bars_no_off_by_one():
    # The reported bug: a long bar reads one cell too long/short. Rendered like the real
    # game (cells edge-to-edge with a bevel), each length must be exact — no off-by-one.
    assert _read_adjacent([[1, 1, 1]]) == [[1, 1, 1]]            # 1x3
    assert _read_adjacent([[1, 1, 1, 1]]) == [[1, 1, 1, 1]]      # 1x4
    assert _read_adjacent([[1, 1, 1, 1, 1]]) == [[1, 1, 1, 1, 1]]  # 1x5
    assert _read_adjacent([[1], [1], [1]]) == [[1], [1], [1]]    # vertical 1x3
    assert _read_adjacent([[1], [1], [1], [1]]) == [[1], [1], [1], [1]]   # vertical 1x4


def test_bar_shares_unit_with_square():
    # A vertical 1x4 bar sharing the cell-pitch with a 2x2 square — neither must distort.
    out = recognize_pieces([render_adjacent([[1], [1], [1], [1]]),
                            render_adjacent([[1, 1], [1, 1]])], CFG, LIB)
    mats = [m.to_matrix() if m else None for m in out]
    assert mats[0] == [[1], [1], [1], [1]]
    assert mats[1] == [[1, 1], [1, 1]]


def test_batch_three_pieces_share_unit():
    # The three slots are recognized together and share one cell-pitch.
    crops = [render([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),   # 3x3
             render([[1, 1, 1], [1, 1, 1]]),               # 2x3
             render([[0, 0, 1], [0, 1, 0], [1, 0, 0]])]    # diagonal-3
    out = recognize_pieces(crops, CFG, LIB)
    mats = [m.to_matrix() for m in out]
    assert mats[0] == [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
    assert mats[1] == [[1, 1, 1], [1, 1, 1]]
    assert mats[2] == [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
