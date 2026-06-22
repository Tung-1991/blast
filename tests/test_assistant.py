from assistant import AssistantController
from board_state import BoardState, FILLED, Shape
from vision_base import VisionResult


class CountingScanner:
    """Stub Scanner that records how many times ADB/vision was hit."""
    def __init__(self):
        self.calls = 0

    def scan(self) -> VisionResult:
        self.calls += 1
        board = BoardState.empty()
        board.cells[0][0] = FILLED
        pieces = [Shape.from_mask([[1]]), Shape.from_mask([[1, 1]]),
                  Shape.from_mask([[1, 1], [1, 1]])]
        return VisionResult(board=board, pieces=pieces, screen_state="playing",
                            confidence=0.95)


def test_scan_updates_mapping_and_calls_adb():
    sc = CountingScanner()
    ac = AssistantController(scanner=sc)
    ac.scan()
    assert sc.calls == 1
    assert ac.board.cells[0][0] == FILLED
    assert ac.pieces[0].cell_count == 1
    assert ac.pieces[2].cell_count == 4


def test_refresh_never_calls_adb():
    sc = CountingScanner()
    ac = AssistantController(scanner=sc)
    ac.scan()                 # 1 ADB call
    for _ in range(5):
        ac.refresh()          # must NOT capture again
    assert sc.calls == 1
    assert ac.adb_calls == 1


def test_user_edited_mapping_is_truth_for_solver():
    sc = CountingScanner()
    ac = AssistantController(scanner=sc)
    ac.scan()
    # User wipes the board and sets a single piece they know is a 1x1.
    for r in range(8):
        for c in range(8):
            ac.set_cell(r, c, 0)
    ac.pieces = [Shape.from_mask([[1]]), None, None]
    ac.user_corrected = True

    outcome = ac.refresh()
    assert sc.calls == 1                       # still no new scan
    assert outcome.route.placed_count == 1     # only the user's single piece
    assert outcome.route.full_three_piece_route
    # The placement must be on the now-empty board the user edited.
    assert outcome.route.moves[0].shape.cell_count == 1


def test_ml_falls_back_to_cpu_without_model():
    ac = AssistantController(use_ml=True, adaptive=None)
    ac.board = BoardState.empty()
    ac.pieces = [Shape.from_mask([[1]]), None, None]
    outcome = ac.refresh()
    assert outcome.effective_mode.startswith("CPU")   # no model -> CPU fallback
    assert "Mode xịn chưa có model" in outcome.note


def test_auto_strategy_open_vs_full():
    from assistant import strategy_from_board
    from board_state import cell_bit
    empty_board = 0
    full_board = 0
    for i in range(50):                       # mostly full
        full_board |= (1 << i)
    assert strategy_from_board(empty_board) > 0.9      # open -> aggressive (combo)
    assert strategy_from_board(full_board) < 0.1       # full -> defensive (survive)


def test_strategy_levels_all_produce_routes():
    for strat in (0.0, 0.5, 1.0):
        ac = AssistantController(strategy=strat, auto_strategy=False, adaptive=None)
        ac.board = BoardState.empty()
        ac.pieces = [Shape.from_mask([[1, 1, 1], [0, 1, 0]]),
                     Shape.from_mask([[1, 1], [1, 1]]), Shape.from_mask([[1]])]
        outcome = ac.refresh()
        assert outcome.route.full_three_piece_route
        assert outcome.route.placed_count == 3
