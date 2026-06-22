from board_state import BOARD_SIZE, Shape, cell_bit
from solver import (
    apply_shape,
    clear_completed_rows_and_columns,
    is_placement_legal,
)


def _row_bits(r, cols):
    bb = 0
    for c in cols:
        bb |= cell_bit(r, c)
    return bb


def test_clear_single_full_row():
    board = _row_bits(0, range(BOARD_SIZE))  # row 0 full
    new_board, info = clear_completed_rows_and_columns(board)
    assert info.rows == 1
    assert info.cols == 0
    assert new_board == 0


def test_clear_single_full_column():
    board = 0
    for r in range(BOARD_SIZE):
        board |= cell_bit(r, 3)  # column 3 full
    new_board, info = clear_completed_rows_and_columns(board)
    assert info.cols == 1
    assert info.rows == 0
    assert new_board == 0


def test_clear_row_and_column_simultaneously():
    board = 0
    for c in range(BOARD_SIZE):
        board |= cell_bit(0, c)       # full row 0
    for r in range(BOARD_SIZE):
        board |= cell_bit(r, 0)       # full column 0
    new_board, info = clear_completed_rows_and_columns(board)
    assert info.rows == 1
    assert info.cols == 1
    # The shared corner cell is cleared once; nothing else remained.
    assert new_board == 0


def test_no_clear_when_incomplete():
    board = _row_bits(0, range(BOARD_SIZE - 1))  # row 0 missing last cell
    new_board, info = clear_completed_rows_and_columns(board)
    assert info.total_lines == 0
    assert new_board == board


def test_placement_legality_bounds_and_overlap():
    shape = Shape.from_mask([[1, 1], [1, 1]])  # 2x2
    assert is_placement_legal(0, shape, 6, 6)
    assert not is_placement_legal(0, shape, 7, 7)  # overflow
    occupied = apply_shape(0, shape, 0, 0)
    assert not is_placement_legal(occupied, shape, 0, 0)  # overlap
    assert is_placement_legal(occupied, shape, 0, 2)
