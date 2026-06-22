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
