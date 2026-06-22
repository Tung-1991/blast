from board_state import BOARD_SIZE, Shape, cell_bit
from heuristic import Heuristic
from solver import solve_three_pieces

H = Heuristic()


def scorer(board):
    return H.board_value(board)


def test_piece_order_can_matter_for_clears():
    # Row 0 is filled except its first two cells (A1, B1). Pieces: a 1x2 that
    # completes the row (clearing it) and two 2x2 squares. The 1x2 must go first
    # in the effective order for the row clear; the solver explores all orderings.
    board = 0
    for c in range(2, BOARD_SIZE):
        board |= cell_bit(0, c)
    domino = Shape.from_mask([[1, 1]])
    square = Shape.from_mask([[1, 1], [1, 1]])
    route = solve_three_pieces(board, domino, square, square, scorer)
    assert route.full_three_piece_route
    # The domino completing row 0 should produce a row clear somewhere.
    assert any(mv.clear.rows >= 1 for mv in route.moves)


def test_route_reports_board_after_with_clear_applied():
    board = 0
    for c in range(BOARD_SIZE - 1):
        board |= cell_bit(0, c)  # row 0 missing only the last cell
    one = Shape.from_mask([[1]])
    route = solve_three_pieces(board, one, one, one, scorer)
    # Find the move that fills the row; its board_after must have row 0 cleared.
    clearing = [mv for mv in route.moves if mv.clear.rows >= 1]
    assert clearing
    mv = clearing[0]
    row0_bits = sum(cell_bit(0, c) for c in range(BOARD_SIZE))
    assert mv.board_after & row0_bits != row0_bits  # row 0 not fully set anymore


def test_moves_use_distinct_slots():
    one = Shape.from_mask([[1]])
    route = solve_three_pieces(0, one, one, one, scorer)
    slots = [mv.piece_slot for mv in route.moves]
    assert sorted(slots) == ["left", "middle", "right"]
