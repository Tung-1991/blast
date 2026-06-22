from board_state import BOARD_SIZE, Shape, cell_bit
from heuristic import Heuristic
from solver import (
    generate_legal_placements,
    solve_three_pieces,
)

H = Heuristic()


def scorer(board):
    return H.board_value(board)


def test_generate_placements_empty_board_1x1():
    one = Shape.from_mask([[1]])
    assert len(generate_legal_placements(0, one)) == BOARD_SIZE * BOARD_SIZE


def test_generate_placements_respects_bounds():
    line = Shape.from_mask([[1, 1, 1, 1, 1]])  # 1x5
    # 8 - 5 + 1 = 4 columns per row, 8 rows
    assert len(generate_legal_placements(0, line)) == 4 * BOARD_SIZE


def test_solver_places_all_three_when_possible():
    one = Shape.from_mask([[1]])
    route = solve_three_pieces(0, one, one, one, scorer)
    assert route.full_three_piece_route
    assert route.placed_count == 3
    assert len(route.moves) == 3
    # Pieces must not overlap.
    occupied = set()
    for mv in route.moves:
        for cell in mv.cells:
            assert cell not in occupied
            occupied.add(cell)


def test_solver_clears_line_and_continues():
    # Pre-fill row 0 except the last 3 cells; give three 1x1 to finish + clear it.
    board = 0
    for c in range(BOARD_SIZE - 3):
        board |= cell_bit(0, c)
    one = Shape.from_mask([[1]])
    route = solve_three_pieces(board, one, one, one, scorer)
    assert route.full_three_piece_route
    # Somewhere along the route a row clear should happen.
    assert any(mv.clear.rows >= 1 for mv in route.moves)


def test_solver_fallback_when_no_full_route():
    # Empties only on the main diagonal: every row and column still has exactly one
    # hole (so nothing clears) and no two empties are adjacent (so no 2x2 fits).
    full = (1 << (BOARD_SIZE * BOARD_SIZE)) - 1
    board = full
    for i in range(BOARD_SIZE):
        board &= ~cell_bit(i, i)
    big = Shape.from_mask([[1, 1], [1, 1]])
    route = solve_three_pieces(board, big, big, big, scorer)
    assert not route.full_three_piece_route
    assert route.placed_count == 0
    assert "No full" in route.note
