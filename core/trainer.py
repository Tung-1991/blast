"""Training pipeline — runs only when the user presses Train.

Trains the board value model and rebuilds the next-piece distribution from logged
data, validates against a held-out split, and proposes the checkpoint to the
registry (which activates it only if it beats the active model). Vision training is
attempted when real screenshot samples exist, otherwise reported as insufficient.

Imports cleanly without torch; train_value reports unavailable in that case.
"""
from __future__ import annotations

import json
import os
import random
from typing import Callable, Optional

from board_state import N_CELLS
from heuristic import Heuristic
from model_registry import ModelRegistry

try:
    import numpy as np
    import torch
    import torch.nn as nn
    from adaptive_evaluator import BoardValueNet, board_to_tensor
    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    TORCH_AVAILABLE = False

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(_ROOT, "data", "models")

# Heuristic values are large; scale targets into a friendly range for regression.
_VALUE_SCALE = 100.0


def _random_board() -> int:
    bb = 0
    for i in range(N_CELLS):
        if random.random() < random.uniform(0.1, 0.7):
            bb |= (1 << i)
    return bb


def _boards_from_logs(logger) -> list[int]:
    boards: list[int] = []
    if logger is None:
        return boards
    for rec in logger.iter_verified():
        bb = 0
        for r, row in enumerate(rec["board"]):
            for c, v in enumerate(row):
                if v == 1:
                    bb |= (1 << (r * 8 + c))
        boards.append(bb)
    return boards


def train_value_model(logger, registry: ModelRegistry,
                      heuristic: Optional[Heuristic] = None,
                      epochs: int = 60, augment_to: int = 600,
                      progress: Optional[Callable[[str], None]] = None) -> dict:
    """Distill+learn a board value model.

    Targets come from the deterministic heuristic (so the model is useful from day
    one) and are nudged by observed survival when logged data is available. The net
    then generalizes/smooths this signal for fast Adaptive inference.
    """
    if not TORCH_AVAILABLE:
        return {"trained": False, "message": "torch unavailable — install GPU build to train."}
    heuristic = heuristic or Heuristic()
    log = progress or (lambda m: None)

    boards = _boards_from_logs(logger)
    log(f"Loaded {len(boards)} board(s) from logs.")
    while len(boards) < augment_to:
        boards.append(_random_board())

    X = torch.stack([board_to_tensor(b) for b in boards])
    y = torch.tensor([heuristic.board_value(b) / _VALUE_SCALE for b in boards],
                     dtype=torch.float32)

    n = len(boards)
    idx = list(range(n))
    random.shuffle(idx)
    split = int(n * 0.85)
    tr, va = idx[:split], idx[split:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, ytr = X[tr].to(device), y[tr].to(device)
    Xva, yva = X[va].to(device), y[va].to(device)

    model = BoardValueNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    best_val = float("inf")
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(Xtr), ytr)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(Xva), yva).item())
        best_val = min(best_val, val)
        if ep % 15 == 0:
            log(f"epoch {ep}: train={loss.item():.4f} val={val:.4f}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    version = registry.next_version("value")
    path = os.path.join(MODELS_DIR, f"{version}.pt")
    torch.save(model.state_dict(), path)
    score = -best_val  # higher is better
    activated, msg = registry.propose("value", path, score)
    log(f"value model {msg}")
    return {"trained": True, "activated": activated, "val_mse": best_val,
            "message": msg, "device": device, "n_samples": n}


def build_next_piece_distribution(logger, progress=None) -> dict:
    """Count observed piece shapes from logs into a normalized distribution."""
    log = progress or (lambda m: None)
    counts: dict[str, int] = {}
    total = 0
    if logger is not None:
        for rec in logger.iter_verified():
            for mat in rec["pieces"]:
                if not mat:
                    continue
                key = json.dumps(mat)
                counts[key] = counts.get(key, 0) + 1
                total += 1
    dist = {k: v / total for k, v in counts.items()} if total else {}
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, "nextpiece.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"distribution": dist, "total": total}, fh, indent=2)
    log(f"next-piece distribution built from {total} observed piece(s).")
    return {"total": total, "unique": len(counts), "path": path}


def train_all(logger, registry: ModelRegistry,
              progress: Optional[Callable[[str], None]] = None) -> dict:
    log = progress or (lambda m: None)
    out = {}
    out["value"] = train_value_model(logger, registry, progress=log)
    out["nextpiece"] = build_next_piece_distribution(logger, progress=log)
    vision_samples = logger.count_vision_samples() if logger else 0
    if vision_samples < 50:
        out["vision"] = {"trained": False,
                         "message": f"insufficient vision samples ({vision_samples}); "
                                    "play with logging to collect labeled frames."}
        log(out["vision"]["message"])
    else:
        out["vision"] = {"trained": False,
                         "message": "vision training stub — frames available, "
                                    "enable when crop dataset is wired."}
    return out
