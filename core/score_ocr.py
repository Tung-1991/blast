"""Read the on-screen score (the big white digits above the board) and detect game-over.

The digits are large, white, on a solid background, in a fixed game font — so simple
segmentation + template matching is robust and dependency-free (OpenCV only). Templates
are captured once from the live game (the font never changes) into ``config/score_glyphs``.

Best-effort by design: until templates exist (or if a digit matches poorly) ``read_score``
returns ``None`` and the caller logs ``score=NULL`` — no harm, the engine never depends on it.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLYPHS_PATH = os.path.join(_ROOT, "config", "score_glyphs.npz")

_GH, _GW = 48, 32          # normalized glyph size for matching
_MATCH_MIN = 0.55          # min normalized-correlation to accept a digit


def _white_mask(gray: np.ndarray) -> np.ndarray:
    # The score text is much brighter than any background here -> Otsu splits it cleanly.
    _t, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m


def score_search_region(board_box) -> tuple[int, int, int, int]:
    """Where to look for the score, derived from the auto-detected board box: the band
    directly above the board, horizontally centered on it. Returns (x, y, w, h)."""
    bx, by, bw, bh = board_box
    x = bx + bw // 6
    w = bw - bw // 3
    y = max(0, int(by - bh * 0.30))
    h = int(by - y - bh * 0.02)
    return (x, y, max(1, w), max(1, h))


def segment_digits(region_bgr: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Find digit glyphs in a score crop. Returns [(x, normalized_glyph), ...] left→right.

    Robust to the score's position within the crop: keeps the tall bright components whose
    height is close to the tallest one (the digits), drops small specks / UI bits."""
    gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
    mask = _white_mask(gray)
    n, _lbl, stats, _cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        boxes.append((x, y, w, h, area))
    if not boxes:
        return []
    max_h = max(b[3] for b in boxes)
    if max_h < 8:
        return []
    out = []
    for x, y, w, h, area in boxes:
        if h < 0.55 * max_h:                 # not a digit (too short)
            continue
        if area < 0.04 * (max_h * max_h):    # speck
            continue
        glyph = mask[y:y + h, x:x + w]
        norm = cv2.resize(glyph, (_GW, _GH), interpolation=cv2.INTER_AREA)
        out.append((x, norm.astype(np.float32)))
    out.sort(key=lambda t: t[0])
    return out


class GlyphStore:
    """Labeled digit templates (one mean image per digit), persisted as an .npz."""

    def __init__(self, templates: dict[int, np.ndarray] | None = None):
        self.templates = templates or {}

    @staticmethod
    def load(path: str = GLYPHS_PATH) -> "GlyphStore":
        if os.path.exists(path):
            data = np.load(path)
            return GlyphStore({int(k): data[k] for k in data.files})
        return GlyphStore()

    def save(self, path: str = GLYPHS_PATH) -> None:
        np.savez(path, **{str(d): t for d, t in self.templates.items()})

    def add(self, digit: int, glyph: np.ndarray) -> None:
        """Running-average a new example into the digit's template."""
        g = glyph.astype(np.float32)
        if digit in self.templates:
            self.templates[digit] = 0.5 * self.templates[digit] + 0.5 * g
        else:
            self.templates[digit] = g

    def classify(self, glyph: np.ndarray) -> tuple[int | None, float]:
        if not self.templates:
            return None, 0.0
        best_d, best_s = None, -1.0
        a = glyph - glyph.mean()
        na = float(np.linalg.norm(a)) or 1.0
        for d, t in self.templates.items():
            b = t - t.mean()
            s = float((a * b).sum() / (na * (np.linalg.norm(b) or 1.0)))  # NCC
            if s > best_s:
                best_d, best_s = d, s
        return best_d, best_s


def read_score(region_bgr: np.ndarray, store: GlyphStore) -> int | None:
    """OCR the score crop. Returns the integer, or None if not confidently readable."""
    digits = segment_digits(region_bgr)
    if not digits:
        return None
    value = 0
    for _x, glyph in digits:
        d, s = store.classify(glyph)
        if d is None or s < _MATCH_MIN:
            return None
        value = value * 10 + d
    return value
