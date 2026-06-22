"""Capture service: turn ADB screenshots into numpy frames + region crops.

Holds the ADB client and decodes PNG bytes into BGR ndarrays in memory. No frames
are written to disk except the controlled training dataset (handled by the logger).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from adb_client import ADBClient
from board_state import BOARD_SIZE, UNCERTAIN
from calibration import Calibration, Region
from vision_base import (
    VisionConfig,
    VisionResult,
    detect_board_region,
    detect_piece_regions,
    recognize_board,
    recognize_pieces,
)


@dataclass
class Frame:
    image: np.ndarray  # BGR
    width: int
    height: int


class CaptureService:
    def __init__(self, adb: ADBClient):
        self.adb = adb

    def connect(self, targets=None) -> str:
        return self.adb.connect(targets)

    def capture(self) -> Frame:
        png = self.adb.screencap_png()
        arr = np.frombuffer(png, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode screenshot PNG from ADB")
        h, w = img.shape[:2]
        return Frame(image=img, width=w, height=h)

    @staticmethod
    def crop(frame: Frame, region: Region) -> np.ndarray:
        x, y, w, h = region.as_tuple()
        x2, y2 = x + w, y + h
        x = max(0, x); y = max(0, y)
        x2 = min(frame.width, x2); y2 = min(frame.height, y2)
        return frame.image[y:y2, x:x2].copy()

    @staticmethod
    def board_crop(frame: Frame, calib: Calibration) -> np.ndarray:
        return CaptureService.crop(frame, calib.board)

    @staticmethod
    def piece_crops(frame: Frame, calib: Calibration) -> list[np.ndarray]:
        return [CaptureService.crop(frame, p) for p in calib.pieces]


class LiveScanner:
    """Implements the Scanner protocol: ADB capture -> stability check -> vision.

    ``calib_provider`` returns the (possibly rescaled) Calibration for a frame size.
    Multiple frames are captured; board cells that disagree across frames are marked
    uncertain so the user resolves them rather than the bot guessing.
    """

    def __init__(self, capture: CaptureService, calib_provider,
                 vision_cfg: VisionConfig, stability_frames: int = 2,
                 auto_board: bool = True, library=None):
        self.capture = capture
        self.calib_provider = calib_provider
        self.vision_cfg = vision_cfg
        self.stability_frames = max(1, stability_frames)
        self.auto_board = auto_board
        self.library = library      # ShapeLibrary for library-anchored piece reading

    def _board_region(self, frame: Frame, calib):
        """Auto-detected board box (adapts to theme/layout). Returns None when no clean
        square board is visible (ad / menu / mid-clear animation) so we don't read
        garbage; falls back to calibration only when auto-detect is disabled."""
        if self.auto_board:
            det = detect_board_region(frame.image)
            return Region(*det) if det is not None else None
        return calib.board

    def _recognize_frame(self, frame: Frame, calib) -> VisionResult:
        board_region = self._board_region(frame, calib)
        if board_region is None:
            # No stable board on screen (ad/menu/animation) -> don't guess.
            from board_state import BoardState
            return VisionResult(board=BoardState.empty(), pieces=[None, None, None],
                                screen_state="no_board", confidence=0.0)
        board = recognize_board(CaptureService.crop(frame, board_region), self.vision_cfg)

        # Build one crop per slot (None = empty), then recognize all together so the 3
        # pieces SHARE a single cell-pitch (far more robust than per-piece guessing).
        crops: list = []
        regions = detect_piece_regions(frame.image, board_region.as_tuple()) \
            if self.auto_board else None
        if regions is not None:
            for reg in regions:
                if reg is None:
                    crops.append(None)
                else:
                    x, y, ww, hh = reg
                    pad = max(12, int(0.2 * max(ww, hh)))   # include some background
                    crops.append(CaptureService.crop(
                        frame, Region(x - pad, y - pad, ww + 2 * pad, hh + 2 * pad)))
        else:
            crops = list(CaptureService.piece_crops(frame, calib))
        pieces = recognize_pieces(crops, self.vision_cfg, self.library)

        n_pieces = sum(1 for p in pieces if p is not None)
        state = "playing" if (board.confidence > 0.4 and n_pieces >= 1) else "uncertain"
        conf = board.confidence * (0.5 + 0.5 * (n_pieces / max(1, len(pieces))))
        return VisionResult(board=board, pieces=pieces, screen_state=state, confidence=conf)

    def scan(self) -> VisionResult:
        results: list[VisionResult] = []
        for _ in range(self.stability_frames):
            frame = self.capture.capture()
            calib = self.calib_provider(frame.width, frame.height)
            results.append(self._recognize_frame(frame, calib))

        base = results[-1]
        if len(results) > 1:
            # Mark disagreeing board cells uncertain.
            for r in range(BOARD_SIZE):
                for c in range(BOARD_SIZE):
                    vals = {res.board.cells[r][c] for res in results}
                    if len(vals) > 1:
                        base.board.cells[r][c] = UNCERTAIN
            base.board.confidence = min(res.board.confidence for res in results)
            # Reconcile pieces across frames: keep a slot's shape only if it agrees in a
            # majority of frames (cuts transient mid-animation misreads); else None.
            base.pieces = self._reconcile_pieces([res.pieces for res in results])
        return base

    @staticmethod
    def _reconcile_pieces(per_frame: list) -> list:
        n_slots = max((len(p) for p in per_frame), default=0)
        need = len(per_frame) // 2 + 1            # majority
        out = []
        for i in range(n_slots):
            counts: dict = {}
            keep = {}
            for pieces in per_frame:
                shape = pieces[i] if i < len(pieces) else None
                key = shape.cells if shape is not None else None
                counts[key] = counts.get(key, 0) + 1
                keep[key] = shape
            best_key, best_n = max(counts.items(), key=lambda kv: kv[1])
            out.append(keep[best_key] if best_n >= need else None)
        return out

