"""Temporal '?' fill: transient uncertain cells get filled from the previous definite read."""
from board_state import BoardState, EMPTY, FILLED, UNCERTAIN
from calibration import Calibration, Region
from capture_service import LiveScanner
from vision_base import VisionResult


def _scanner():
    calib = Calibration(board=Region(45, 340, 990, 985),
                        pieces=[Region(120, 1440, 300, 300)] * 3, screen_size=(1080, 1920))
    return LiveScanner(capture=None, calib_provider=lambda w, h: calib,
                       vision_cfg=None, auto_board=True)


def _vr(cells):
    return VisionResult(board=BoardState(cells=[row[:] for row in cells], confidence=1.0),
                        pieces=[None, None, None], screen_state="playing", confidence=1.0,
                        board_region=(45, 340, 990, 985))


def test_uncertain_filled_from_previous():
    ls = _scanner()
    clean = [[EMPTY] * 8 for _ in range(8)]
    clean[0][0] = FILLED
    ls._fill_uncertain(_vr(clean))             # 1st scan: store the definite board

    nxt = [[EMPTY] * 8 for _ in range(8)]
    nxt[0][0] = UNCERTAIN                       # effect briefly obscured (0,0)
    base = _vr(nxt)
    ls._fill_uncertain(base)
    assert base.board.cells[0][0] == FILLED     # filled from the previous read, no '?'


def test_no_fill_without_history():
    ls = _scanner()
    cells = [[EMPTY] * 8 for _ in range(8)]
    cells[3][3] = UNCERTAIN
    base = _vr(cells)
    ls._fill_uncertain(base)
    assert base.board.cells[3][3] == UNCERTAIN  # nothing to fill from -> stays '?'


def test_skipped_when_no_board():
    ls = _scanner()
    cells = [[FILLED] * 8 for _ in range(8)]
    base = VisionResult(board=BoardState(cells=cells, confidence=0.0),
                        pieces=[None] * 3, screen_state="no_board", confidence=0.0)
    ls._fill_uncertain(base)
    assert ls._prev_board is None               # ads/menus don't seed the history
