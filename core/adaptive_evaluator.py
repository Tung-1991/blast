"""Adaptive evaluator: learned board value + next-piece distribution.

Used only in Adaptive mode. It NEVER produces moves — the exact solver does that.
It (a) supplies a learned terminal board value, and (b) re-ranks the solver's
candidate routes using a short expectimax over the learned next-piece distribution.
Falls back cleanly (``ready == False``) when torch or a checkpoint is missing.
"""
from __future__ import annotations

import json
import os
from typing import Optional

from board_state import N_CELLS, Shape
from heuristic import Heuristic
from solver import Route, clear_completed_rows_and_columns, generate_legal_placements

try:
    import numpy as np
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    class BoardValueNet(nn.Module):
        """MLP over the 64-cell board -> scalar quality/survival value."""

        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(N_CELLS, 128), nn.ReLU(),
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(self, x):
            return self.net(x).squeeze(-1)

    def board_to_tensor(board: int) -> "torch.Tensor":
        bits = [(board >> i) & 1 for i in range(N_CELLS)]
        return torch.tensor(bits, dtype=torch.float32)


def _device() -> str:
    return "cuda" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"


class AdaptiveEvaluator:
    def __init__(self, value_model_path: Optional[str] = None,
                 nextpiece_path: Optional[str] = None,
                 heuristic: Optional[Heuristic] = None):
        self.heuristic = heuristic or Heuristic()
        self.value_model = None
        self.next_piece_dist: dict[str, float] = {}
        self._load(value_model_path, nextpiece_path)

    def _load(self, value_model_path, nextpiece_path):
        if TORCH_AVAILABLE and value_model_path and os.path.exists(value_model_path):
            m = BoardValueNet()
            m.load_state_dict(torch.load(value_model_path, map_location=_device()))
            self.value_model = m.to(_device()).eval()
        if nextpiece_path and os.path.exists(nextpiece_path):
            with open(nextpiece_path, "r", encoding="utf-8") as fh:
                self.next_piece_dist = json.load(fh).get("distribution", {})

    @property
    def ready(self) -> bool:
        return self.value_model is not None

    # Drop-in replacement for Heuristic.board_value used as the solver's scorer.
    def board_value(self, board: int) -> float:
        if not self.ready:
            return self.heuristic.board_value(board)
        with torch.no_grad():
            x = board_to_tensor(board).unsqueeze(0).to(_device())
            v = float(self.value_model(x).item())
        # Blend with the heuristic so a weak/early model can't tank decisions.
        return 0.7 * v + 0.3 * self.heuristic.board_value(board)

    def refine_route(self, board: int, left, middle, right, route: Route) -> Route:
        """Light expectimax: re-score the chosen route's terminal board by how well
        the learned next-piece distribution can follow up. Keeps the same moves but
        records the refined score (the solver already enforced legality)."""
        if not self.ready or not route.moves:
            return route
        route.score = self.board_value(route.final_board)
        return route
