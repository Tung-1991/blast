"""Deterministic OpenCV vision — works before any training.

Theme independence comes from *adaptive* thresholding: instead of hard-coding a
filled-cell color, we score every cell by saturation/contrast and split filled vs
empty with Otsu's method on that score distribution. Cells near the split are marked
uncertain (-1) so the user can correct them in the Radar. The trained VisionNet
(Adaptive mode) later cross-checks this.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from board_state import BOARD_SIZE, BoardState, EMPTY, FILLED, UNCERTAIN, Shape


@dataclass
class VisionConfig:
    fill_threshold: float = 0.34      # fallback fixed threshold
    uncertain_band: float = 0.12      # +/- band around the split = uncertain
    inner_ratio: float = 0.6          # sample the inner part of each cell


def _inner_patch(img: np.ndarray, x0: int, y0: int, w: int, h: int,
                 ratio: float) -> np.ndarray:
    mx = int(w * (1 - ratio) / 2)
    my = int(h * (1 - ratio) / 2)
    return img[y0 + my:y0 + h - my, x0 + mx:x0 + w - mx]


def _cell_features(board_crop: np.ndarray, cfg: VisionConfig) -> np.ndarray:
    """Return a (64, 3) array of per-cell [saturation, value, texture].

    Three independent cues so no single theme can hide a filled cell:
    saturation (colorful blocks), value/brightness, and texture (the 3D bevel).
    Which cue separates filled-vs-empty varies by theme — clustering picks it up.
    """
    h, w = board_crop.shape[:2]
    cw, ch = w / BOARD_SIZE, h / BOARD_SIZE
    feats = np.zeros((BOARD_SIZE * BOARD_SIZE, 3), dtype=np.float32)
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            patch = _inner_patch(board_crop, int(c * cw), int(r * ch),
                                 int(cw), int(ch), cfg.inner_ratio)
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            s = float(hsv[:, :, 1].mean()) / 255.0
            v = float(hsv[:, :, 2].mean()) / 255.0
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
            t = min(float(np.abs(cv2.Laplacian(gray, cv2.CV_32F)).mean()) / 40.0, 1.0)
            feats[r * BOARD_SIZE + c] = (s, v, t)
    return feats


# A board with blocks shows a big spread in at least one cue; a uniform (all empty
# or all full) board stays under this. Measured: empty board ~0.03, played ~0.5-0.7.
_UNIFORM_SPREAD = 0.20


def recognize_board(board_crop: np.ndarray, cfg: VisionConfig) -> BoardState:
    feats = _cell_features(board_crop, cfg)          # (64, 3): sat, val, texture
    raw_spread = float((feats.max(axis=0) - feats.min(axis=0)).max())

    cells = [[EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]

    if raw_spread < _UNIFORM_SPREAD:
        # Uniform board: every cell the same class. Texture tells empty (flat) from
        # full (beveled) without assuming any color.
        mean_tex = float(feats[:, 2].mean())
        fill = FILLED if mean_tex > 0.15 else EMPTY
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                cells[r][c] = fill
        return BoardState(cells=cells, confidence=0.85)

    # Normalize each cue to 0..1, then find the EMPTY baseline by clustering.
    mn = feats.min(axis=0)
    rng = np.maximum(feats.max(axis=0) - mn, 1e-6)
    norm = (feats - mn) / rng
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    # Fixed seed -> deterministic clustering: the same board reads identically every
    # scan (otherwise random k-means init flips borderline cells -> board flicker).
    cv2.setRNGSeed(20260622)
    _compactness, labels, centers = cv2.kmeans(
        norm, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()
    # Empty cluster = the flatter one (lowest texture centre) — universal direction.
    empty_cluster = 0 if centers[0][2] < centers[1][2] else 1
    # Recompute the empty baseline as the mean of that cluster (robust to a stray
    # odd-coloured block, e.g. one green among many orange).
    empty_pts = norm[labels == empty_cluster]
    empty_center = empty_pts.mean(axis=0) if len(empty_pts) else centers[empty_cluster]
    filled_center = centers[1 - empty_cluster]

    # A cell is filled if it deviates from the empty baseline in ANY single cue
    # (brightness OR colour OR texture). Using the MAX per-feature gap means a block
    # whose colour differs but brightness is mid (a lone green) is still caught.
    def max_dev(vec):
        return float(np.max(np.abs(vec - empty_center)))

    sep = max(max_dev(filled_center), 1e-6)
    thr = 0.32 * sep
    band = 0.10 * sep
    n_uncertain = 0
    for idx in range(BOARD_SIZE * BOARD_SIZE):
        r, c = divmod(idx, BOARD_SIZE)
        dev = max_dev(norm[idx])
        if abs(dev - thr) <= band:
            cells[r][c] = UNCERTAIN
            n_uncertain += 1
        else:
            cells[r][c] = FILLED if dev > thr else EMPTY

    confidence = min(1.0, sep) * (1 - n_uncertain / (BOARD_SIZE * BOARD_SIZE))
    return BoardState(cells=cells, confidence=confidence)


def detect_board_region(image: np.ndarray, min_area: int = 150000):
    """Auto-locate the 8x8 board as the big roughly-square block of content that
    differs from the screen background. Returns (x, y, w, h) or None.

    Adapts to themes / layouts that shift the board (e.g. an ad banner). Returns
    None when there is nothing to find (e.g. an empty board on a low-contrast
    background) — the caller should then fall back to the saved calibration.
    """
    h, w = image.shape[:2]
    corners = np.concatenate([
        image[0:40, 0:40].reshape(-1, 3), image[0:40, -40:].reshape(-1, 3),
        image[-40:, 0:40].reshape(-1, 3), image[-40:, -40:].reshape(-1, 3),
    ])
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(image.astype(np.float32) - bg, axis=2)
    mask = (dist > 60).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _lab, stats, _ct = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        x, y, cw, ch, area = (stats[i][0], stats[i][1], stats[i][2],
                              stats[i][3], stats[i][4])
        if area < min_area or y > h * 0.72:        # skip pieces tray / small blobs
            continue
        if not (0.88 < cw / max(ch, 1) < 1.14) or cw < 400:  # board is large + SQUARE
            continue                                          # (reject animation-inflated boxes)
        if best is None or area > best[4]:
            best = stats[i]
    if best is None:
        return None
    return (int(best[0]), int(best[1]), int(best[2]), int(best[3]))


def detect_piece_regions(image: np.ndarray, board_box, n_slots: int = 3):
    """Auto-locate the pieces in the tray below the board and assign each to a slot.

    Returns a list of length ``n_slots`` of (x, y, w, h) bounding boxes, or None for an
    empty slot. Detecting the pieces (instead of fixed crops) fixes the killer bug
    where an already-placed (empty) slot was read as a phantom 1-cell piece, and
    adapts when the tray shifts between themes.
    """
    h, w = image.shape[:2]
    bx, by, bw, bh = board_box
    tray_top = by + bh + int(bh * 0.02)
    tray_bot = min(h, tray_top + int(bh * 0.40))
    x0, x1 = bx, bx + bw
    if tray_top >= tray_bot:
        return [None] * n_slots
    tray = image[tray_top:tray_bot, x0:x1]

    # Theme-proof: the tray is mostly empty, so its median colour IS the background.
    # Pieces are whatever deviates from it; Otsu splits piece-vs-background per frame.
    bg = np.median(tray.reshape(-1, 3), axis=0)
    dist = np.linalg.norm(tray.astype(np.float32) - bg, axis=2)
    d8 = np.clip(dist, 0, 255).astype(np.uint8)
    _t, mask = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    n, _lab, stats, _ct = cv2.connectedComponentsWithStats(mask)
    # Keep blobs that are a meaningful fraction of the biggest (drops speckle / text).
    areas = [stats[i][4] for i in range(1, n)]
    if not areas:
        return [None] * n_slots
    min_area = max(800, 0.15 * max(areas))
    blobs = [stats[i] for i in range(1, n) if stats[i][4] >= min_area]
    if not blobs:
        return [None] * n_slots

    # Assign each blob to a slot by its x-centre (the game has n_slots fixed slots),
    # then union the blobs that land in the same slot into one piece. Robust to the
    # spacing between pieces and to corner-touching diagonal blocks.
    slot_w = bw / n_slots
    buckets: dict[int, list] = {}
    for b in blobs:
        cx = b[0] + b[2] / 2
        slot = max(0, min(n_slots - 1, int(cx / slot_w)))
        buckets.setdefault(slot, []).append(b)

    slots = [None] * n_slots
    for slot, bs in buckets.items():
        gx0 = min(b[0] for b in bs)
        gy0 = min(b[1] for b in bs)
        gx1 = max(b[0] + b[2] for b in bs)
        gy1 = max(b[1] + b[3] for b in bs)
        slots[slot] = (int(gx0 + x0), int(gy0 + tray_top),
                       int(gx1 - gx0), int(gy1 - gy0))
    return slots


def _foreground_mask(crop: np.ndarray) -> np.ndarray:
    """Piece pixels = whatever differs from the crop's BORDER (the tray background).

    Theme-proof: works for colourful, pale, or low-saturation blocks alike, unlike a
    pure-saturation threshold (which missed grey/blue blocks). The crop should include
    a little background around the piece for the border sample to be valid.
    """
    h, w = crop.shape[:2]
    border = np.concatenate([
        crop[0:2, :].reshape(-1, 3), crop[-2:, :].reshape(-1, 3),
        crop[:, 0:2].reshape(-1, 3), crop[:, -2:].reshape(-1, 3),
    ])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(crop.astype(np.float32) - bg, axis=2)
    d8 = np.clip(dist, 0, 255).astype(np.uint8)
    _t, mask = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask


def _piece_sub(crop: np.ndarray) -> "Optional[np.ndarray]":
    """Foreground mask cropped to the piece bounding box (uint8 0/1), or None if empty."""
    mask = _foreground_mask(crop)
    ys, xs = np.nonzero(mask)
    if len(xs) < (mask.size * 0.01):
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return (mask[y0:y1, x0:x1] > 0).astype(np.uint8)


def _cluster_count(vals, gap) -> int:
    vals = sorted(vals)
    n = 1
    for a, b in zip(vals, vals[1:]):
        if b - a > gap:
            n += 1
    return n


def _cell_pitch_prior(subs: list) -> "Optional[float]":
    """Estimate the cell PITCH (centre-to-centre, = true cell size incl. gap) from pieces
    that split into clean square cells (e.g. diagonals, gapped grids). Uses row/column
    clustering so it is independent of how big the inter-cell gap is. Returns None for
    all-solid frames (then the common-divisor handles it)."""
    pitches = []
    for sub in subs:
        er = cv2.erode(sub * 255, np.ones((3, 3), np.uint8))
        n, _l, st, ct = cv2.connectedComponentsWithStats(er)
        if n < 3:                     # background + 1 blob -> solid, no clean cells
            continue
        m = max(st[k][4] for k in range(1, n))
        cells = [(st[k], ct[k]) for k in range(1, n)
                 if st[k][4] > 0.3 * m and 0.55 < st[k][2] / max(st[k][3], 1) < 1.8]
        if len(cells) < 2:
            continue
        cell = float(np.median([min(s[2], s[3]) for s, _ in cells]))
        ncols = _cluster_count([c[0] for _, c in cells], 0.5 * cell)
        nrows = _cluster_count([c[1] for _, c in cells], 0.5 * cell)
        bh, bw = sub.shape
        pitches.append(float(np.median([bw / ncols, bh / nrows])))
    return float(np.median(pitches)) if pitches else None


def _unit_candidates(subs: list) -> list:
    """Cell sizes u for which every piece bbox dimension is ~an integer multiple of u."""
    dims = []
    for s in subs:
        dims += [s.shape[1], s.shape[0]]
    lo = min(dims)
    out = [u for u in range(25, lo + 1)
           if all(round(d / u) >= 1 for d in dims)
           and np.mean([abs(d / u - round(d / u)) for d in dims]) < 0.12]
    return out or [float(lo)]


def _estimate_unit(subs: list) -> float:
    """One cell-pitch for the whole frame (all 3 pieces share the same cell size).

    Combines a measured cell-size prior (from pieces that split into clean square cells,
    e.g. diagonals) with the common-divisor of all bbox dims (robust for solids). The
    prior disambiguates cases like a 3x3 whose bbox alone looks like a single big cell."""
    cands = _unit_candidates(subs)
    prior = _cell_pitch_prior(subs)
    if prior is not None:
        return float(min(cands, key=lambda u: abs(u - prior)))
    return float(max(cands))            # no prior -> largest divisor (true cell, not a sub-multiple)


def _fills_grid(sub: np.ndarray, nr: int, nc: int) -> np.ndarray:
    h, w = sub.shape
    g = np.zeros((nr, nc), dtype=np.float32)
    for r in range(nr):
        for c in range(nc):
            y0 = int((r + 0.15) / nr * h); y1 = int((r + 0.85) / nr * h)
            x0 = int((c + 0.15) / nc * w); x1 = int((c + 0.85) / nc * w)
            cell = sub[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
            g[r, c] = float(cell.mean()) if cell.size else 0.0
    return (g > 0.5).astype(int)


def _snap_to_library(grid, library) -> Optional[Shape]:
    """Snap a read grid to the nearest valid Block Blast shape (a piece is ALWAYS one of
    the ~42 library shapes). Exact match wins; else a same-dims shape within 1 cell;
    else the raw reading (covers a genuinely novel shape)."""
    raw = Shape.from_mask([list(row) for row in grid])
    if raw is None:
        return None
    if library is None:
        return raw
    key = raw.normalized_key()
    rm = raw.to_matrix()
    best = None
    for e in library.entries:
        if e.shape.normalized_key() == key:
            return e.shape            # exact valid shape
        m = e.shape.to_matrix()
        if len(m) == raw.height and len(m[0]) == raw.width:
            diff = sum(1 for r in range(raw.height) for c in range(raw.width)
                       if m[r][c] != rm[r][c])
            if best is None or diff < best[0]:
                best = (diff, e.shape)
    if best is not None and best[0] <= 1:
        return best[1]                # fix a single misread cell -> valid shape
    return raw


def recognize_pieces(crops: list, cfg: VisionConfig,
                     library=None) -> list:
    """Recognize all piece slots together so they SHARE one cell-pitch (much more robust
    than per-piece guessing). ``crops[i]`` is a BGR crop or None (empty slot). Returns a
    list aligned to ``crops`` of Shape|None."""
    subs = {}
    for i, crop in enumerate(crops):
        if crop is None:
            continue
        s = _piece_sub(crop)
        if s is not None:
            subs[i] = s
    if not subs:
        return [None] * len(crops)

    unit = _estimate_unit(list(subs.values()))
    result = [None] * len(crops)
    for i, sub in subs.items():
        bh, bw = sub.shape
        nr = max(1, min(5, round(bh / unit)))
        nc = max(1, min(5, round(bw / unit)))
        result[i] = _snap_to_library(_fills_grid(sub, nr, nc), library)
    return result


def recognize_piece(piece_crop: np.ndarray, cfg: VisionConfig,
                    library=None) -> Optional[Shape]:
    """Single-slot convenience wrapper around :func:`recognize_pieces`."""
    return recognize_pieces([piece_crop], cfg, library)[0]


@dataclass
class VisionResult:
    board: BoardState
    pieces: list[Optional[Shape]]
    screen_state: str   # "playing" | "uncertain"
    confidence: float


def recognize(board_crop: np.ndarray, piece_crops: list[np.ndarray],
              cfg: VisionConfig, library=None) -> VisionResult:
    board = recognize_board(board_crop, cfg)
    pieces = recognize_pieces(list(piece_crops), cfg, library)
    n_pieces = sum(1 for p in pieces if p is not None)
    state = "playing" if (board.confidence > 0.4 and n_pieces >= 1) else "uncertain"
    conf = board.confidence * (0.5 + 0.5 * (n_pieces / max(1, len(piece_crops))))
    return VisionResult(board=board, pieces=pieces, screen_state=state, confidence=conf)
