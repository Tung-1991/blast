from board_state import BOARD_SIZE, cell_bit
from heuristic import (
    Heuristic,
    count_dead_corners,
    count_isolated_holes,
    largest_empty_region,
)

H = Heuristic()


def test_empty_board_scores_higher_than_dense_board():
    empty = 0
    dense = 0
    # Fill a checkerboard-ish dense pattern leaving fragmented holes.
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if (r + c) % 2 == 0:
                dense |= cell_bit(r, c)
    assert H.board_value(empty) > H.board_value(dense)


def test_largest_region_full_on_empty():
    assert largest_empty_region(0) == BOARD_SIZE * BOARD_SIZE


def test_isolated_hole_detected():
    # Fill everything, then open a single isolated cell surrounded by filled cells.
    full = (1 << (BOARD_SIZE * BOARD_SIZE)) - 1
    board = full & ~cell_bit(4, 4)
    assert count_isolated_holes(board) == 1


def test_dead_corner_detected():
    full = (1 << (BOARD_SIZE * BOARD_SIZE)) - 1
    board = full & ~cell_bit(0, 0)  # only corner A1 empty, neighbors filled
    assert count_dead_corners(board) == 1


def test_fragmented_board_penalized_vs_clean():
    # Same number of filled cells, but one keeps a clean open region and the other
    # scatters holes. The clean board should score higher.
    clean = 0
    for r in range(4):
        for c in range(BOARD_SIZE):
            clean |= cell_bit(r, c)  # top half solid, bottom half fully open
    scattered = 0
    count = 0
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if (r * BOARD_SIZE + c) % 2 == 0 and count < 32:
                scattered |= cell_bit(r, c)
                count += 1
    assert H.board_value(clean) > H.board_value(scattered)
