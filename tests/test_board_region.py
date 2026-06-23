"""Board-region selection: inflated auto-detections (glowing-border skins) must fall back
to the calibration box, good detections are used, no-board stays None."""
import numpy as np

import capture_service
from calibration import Calibration, Region
from capture_service import Frame, LiveScanner


def _scanner():
    calib = Calibration(board=Region(45, 340, 990, 985),
                        pieces=[Region(120, 1440, 300, 300), Region(420, 1440, 300, 300),
                                Region(740, 1440, 300, 300)],
                        screen_size=(1080, 1920))
    ls = LiveScanner(capture=None, calib_provider=lambda w, h: calib,
                     vision_cfg=None, auto_board=True)
    return ls, calib


def _frame():
    return Frame(image=np.zeros((1920, 1080, 3), np.uint8), width=1080, height=1920)


def test_good_detection_used(monkeypatch):
    ls, calib = _scanner()
    monkeypatch.setattr(capture_service, "detect_board_region", lambda img: (59, 322, 964, 978))
    assert ls._board_region(_frame(), calib).as_tuple() == (59, 322, 964, 978)


def test_inflated_box_falls_back_to_calibration(monkeypatch):
    ls, calib = _scanner()
    for inflated in [(0, 322, 1023, 978), (25, 305, 1031, 995)]:   # glow-inflated
        monkeypatch.setattr(capture_service, "detect_board_region", lambda img, b=inflated: b)
        assert ls._board_region(_frame(), calib).as_tuple() == calib.board.as_tuple()


def test_no_board_stays_none(monkeypatch):
    ls, calib = _scanner()
    monkeypatch.setattr(capture_service, "detect_board_region", lambda img: None)
    assert ls._board_region(_frame(), calib) is None
