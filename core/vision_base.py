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
    sg = _piece_sub_gray(crop)
    return sg[0] if sg is not None else None


def _piece_sub_gray(crop: np.ndarray):
    """Return (mask-bbox uint8 0/1, grayscale-bbox) for the piece, or None if empty.
    The grayscale is used for internal-bevel pitch detection on solid pieces."""
    mask = _foreground_mask(crop)
    ys, xs = np.nonzero(mask)
    if len(xs) < (mask.size * 0.01):
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    sub = (mask[y0:y1, x0:x1] > 0).astype(np.uint8)
    gray = cv2.cvtColor(crop[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return sub, gray


def _cluster_count(vals, gap) -> int:
    vals = sorted(vals)
    n = 1
    for a, b in zip(vals, vals[1:]):
        if b - a > gap:
            n += 1
    return n


def _bevel_pitch(gray: np.ndarray) -> "Optional[float]":
    """Detect the cell pitch of a SOLID piece via the periodicity of its internal bevel
    lines (autocorrelation of the edge projection). Catches 2x2/3x3 that don't split
    into separate components, so they aren't misread as a single 1x1 cell."""
    h, w = gray.shape
    if h < 30 or w < 30:
        return None
    periods = []
    for is_x, n in ((True, w), (False, h)):
        sob = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1 if is_x else 0, 0 if is_x else 1, ksize=3))
        prof = sob.sum(axis=0 if is_x else 1).astype(np.float64)
        prof = prof - prof.mean()
        if not np.any(prof):
            periods.append(None); continue
        ac = np.correlate(prof, prof, "full")[len(prof) - 1:]
        lo, hi = max(20, int(n * 0.17)), int(n * 0.6) + 1
        if hi <= lo or ac[0] <= 0:
            periods.append(None); continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        periods.append(float(lag) if ac[lag] > 0.25 * ac[0] else None)
    px, py = periods
    # Only trust the bevel pitch when BOTH axes find the SAME period (a real square cell
    # grid, e.g. a solid 2x2/3x3). Disagreement = noise/thin bar -> defer to divisor.
    if px is not None and py is not None and abs(px - py) <= 0.25 * max(px, py):
        return (px + py) / 2
    return None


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
    """Cell sizes u for which EVERY piece bbox dimension is ~an integer multiple of u.

    Uses the MAX rounding error (not the mean): a wrong unit that fits some dims but
    badly misses others (e.g. fits the 161s as 2 cells but not the 107s) must be
    rejected — averaging would let it slip through and over-estimate the cell size."""
    dims = []
    for s in subs:
        dims += [s.shape[1], s.shape[0]]
    lo = min(dims)
    out = [u for u in range(25, lo + 1)
           if all(round(d / u) >= 1 for d in dims)
           and max(abs(d / u - round(d / u)) for d in dims) < 0.15]
    return out or [float(lo)]


def _estimate_unit(subs: list, grays: "Optional[list]" = None) -> float:
    """One cell-pitch for the whole frame (all 3 pieces share the same cell size).

    Priors (in order): clean split cells (diagonals/gapped), then internal bevel
    periodicity (solid 2x2/3x3). The prior picks among the common-divisor candidates
    (cell sizes that divide every bbox evenly). Without any prior, the largest divisor."""
    cands = _unit_candidates(subs)
    prior = _cell_pitch_prior(subs)
    if prior is None and grays:
        bevels = [b for g in grays if (b := _bevel_pitch(g)) is not None]
        if bevels:
            prior = float(np.median(bevels))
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
    grays = {}
    for i, crop in enumerate(crops):
        if crop is None:
            continue
        sg = _piece_sub_gray(crop)
        if sg is not None:
            subs[i], grays[i] = sg
    if not subs:
        return [None] * len(crops)

    sub_list = list(subs.values())
    unit = _choose_unit(sub_list, list(grays.values()), library)
    result = [None] * len(crops)
    for i, sub in subs.items():
        bh, bw = sub.shape
        nr = max(1, min(5, round(bh / unit)))
        nc = max(1, min(5, round(bw / unit)))
        result[i] = _snap_to_library(_fills_grid(sub, nr, nc), library)
    return result


def _unit_quality(subs: list, unit: float, library) -> int:
    """How many of the pieces snap to a REAL library shape at this cell-pitch. A too-small
    unit inflates a piece into a 10-14 cell blob that matches nothing (score 0); the true
    cell size makes every piece a valid Block Blast shape. (Cell count is not scored — both
    a solid 2x2 and a solid 3x3 are valid; the geometric prior disambiguates those.)"""
    if library is None:
        return 0
    lib_keys = {e.shape.normalized_key() for e in library.entries}
    good = 0
    for sub in subs:
        bh, bw = sub.shape
        nr, nc = round(bh / unit), round(bw / unit)
        if not (1 <= nr <= 5 and 1 <= nc <= 5):
            continue
        shape = _snap_to_library(_fills_grid(sub, nr, nc), library)
        if shape is not None and shape.normalized_key() in lib_keys:
            good += 1
    return good


def _choose_unit(subs: list, grays: list, library) -> float:
    """Pick the shared cell-pitch. Two signals combine: (1) the GAME CONSTRAINT — try every
    plausible cell size (each bbox dim / 1..5) and keep those that make the most pieces snap
    to real library shapes (rejects beveled-block sub-multiples that inflate a piece into a
    blob); (2) the geometric prior (clean-cell gaps, else bevel period) — among the
    library-valid candidates, pick the one closest to it (disambiguates solid 2x2 vs 3x3).
    Falls back to the geometric estimate when there is no library."""
    if library is None:
        return _estimate_unit(subs, grays)
    dims = [d for s in subs for d in (s.shape[0], s.shape[1])]
    cands = sorted({round(d / n) for d in dims for n in range(1, 6) if 24 <= d / n <= 120})
    if not cands:
        return _estimate_unit(subs, grays)

    quality = {u: _unit_quality(subs, u, library) for u in cands}
    best = max(quality.values())
    if best == 0:                               # nothing snaps to a real shape -> geometry
        return _estimate_unit(subs, grays)
    valid = [u for u in cands if quality[u] == best]

    def max_err(u):
        return max(abs(d / u - round(d / u)) for d in dims)

    # The true cell makes EVERY bbox dim ~an integer number of cells -> lowest rounding
    # error. This fixes 1xN bars read one cell too long/short (a too-small unit splits a
    # 1x4 into a still-valid 1x5). The one case it can't tell apart is a lone solid square
    # (a 3x3 bbox is exactly divisible by both the 2- and 3-cell pitch) -> defer to the
    # gap-based pitch, but ONLY when that pitch points to a clean-fitting candidate.
    struct = _cell_pitch_prior(subs)
    if struct is not None:
        u_s = min(valid, key=lambda u: abs(u - struct))
        if max_err(u_s) < 0.18:
            return float(u_s)
    return float(min(valid, key=lambda u: (max_err(u), -u)))


def recognize_piece(piece_crop: np.ndarray, cfg: VisionConfig,
                    library=None) -> Optional[Shape]:
    """Single-slot convenience wrapper around :func:`recognize_pieces`."""
    return recognize_pieces([piece_crop], cfg, library)[0]


@dataclass
class VisionResult:
    board: BoardState
    pieces: list[Optional[Shape]]
    screen_state: str   # "playing" | "uncertain" | "no_board"
    confidence: float
    board_region: "Optional[tuple]" = None     # (x,y,w,h) board box used for this frame
    piece_regions: "Optional[list]" = None      # per-slot (x,y,w,h) tray box or None
    # ^ geometry exposed so auto-play drags using the exact pixels it read.
    score: "Optional[int]" = None               # OCR'd on-screen score (None if unreadable)


def recognize(board_crop: np.ndarray, piece_crops: list[np.ndarray],
              cfg: VisionConfig, library=None) -> VisionResult:
    board = recognize_board(board_crop, cfg)
    pieces = recognize_pieces(list(piece_crops), cfg, library)
    n_pieces = sum(1 for p in pieces if p is not None)
    state = "playing" if (board.confidence > 0.4 and n_pieces >= 1) else "uncertain"
    conf = board.confidence * (0.5 + 0.5 * (n_pieces / max(1, len(piece_crops))))
    return VisionResult(board=board, pieces=pieces, screen_state=state, confidence=conf)
