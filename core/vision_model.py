"""Trained vision (Adaptive mode). Optional — imports cleanly without torch.

A compact CNN predicts 8x8 board occupancy from the board crop. In Adaptive mode it
cross-checks the deterministic vision; disagreements become uncertain cells the user
resolves. Training lives in trainer.py.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only on CPU-only installs
    TORCH_AVAILABLE = False


def torch_device() -> str:
    if TORCH_AVAILABLE and torch.cuda.is_available():
        return "cuda"
    return "cpu"


if TORCH_AVAILABLE:

    class BoardVisionNet(nn.Module):
        """Tiny CNN: 1x64x64 board crop -> 8x8 occupancy logits."""

        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),   # 32
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # 16
                nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),  # 8
            )
            self.head = nn.Conv2d(32, 1, 1)  # -> 1x8x8

        def forward(self, x):
            return self.head(self.features(x)).squeeze(1)  # (B,8,8)

    def preprocess_board_crop(crop_bgr: np.ndarray) -> "torch.Tensor":
        import cv2
        img = cv2.resize(crop_bgr, (64, 64))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)


def load_vision_model(path: Optional[str]):
    if not TORCH_AVAILABLE or not path or not os.path.exists(path):
        return None
    model = BoardVisionNet()
    model.load_state_dict(torch.load(path, map_location=torch_device()))
    model.to(torch_device()).eval()
    return model


def predict_occupancy(model, crop_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Return an 8x8 array of fill probabilities, or None if unavailable."""
    if model is None or not TORCH_AVAILABLE:
        return None
    with torch.no_grad():
        x = preprocess_board_crop(crop_bgr).to(torch_device())
        logits = model(x)[0]
        probs = torch.sigmoid(logits).cpu().numpy()
    return probs
