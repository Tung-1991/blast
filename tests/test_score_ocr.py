"""Score OCR: segmentation + template matching round-trip (synthetic digits, no ADB)."""
import cv2
import numpy as np

from score_ocr import GlyphStore, read_score, score_search_region, segment_digits


def _render(text: str, w: int = 520, h: int = 140) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (90, 60, 40)              # solid dark-ish background (like the game)
    cv2.putText(img, text, (12, 104), cv2.FONT_HERSHEY_SIMPLEX, 3.0,
                (255, 255, 255), 8, cv2.LINE_AA)
    return img


def _trained_store() -> GlyphStore:
    store = GlyphStore()
    for d in range(10):                       # render each digit alone (no merging)
        digs = segment_digits(_render(str(d), w=160))
        assert len(digs) == 1, f"digit {d}: {len(digs)} glyphs"
        store.add(d, digs[0][1])
    return store


def test_segments_each_digit():
    assert len(segment_digits(_render("1 7 2 0"))) == 4


def test_read_score_roundtrip():
    store = _trained_store()
    assert read_score(_render("1 7 2 0"), store) == 1720
    assert read_score(_render("3 9 0 5 6"), store) == 39056


def test_read_score_none_without_templates():
    assert read_score(_render("1 2 3"), GlyphStore()) is None


def test_score_search_region_above_board():
    bx, by, bw, bh = 60, 322, 960, 978
    x, y, w, h = score_search_region((bx, by, bw, bh))
    assert y < by and y + h <= by          # region sits above the board
    assert x >= bx and x + w <= bx + bw     # horizontally within the board span
