"""Model registry: tracks the active checkpoint per model kind and only promotes a
new checkpoint when validation says it is genuinely better.

No torch dependency — pure bookkeeping over JSON so it works even on CPU-only setups.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict
from typing import Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODELS_DIR = os.path.join(_ROOT, "data", "models")
REGISTRY_PATH = os.path.join(DEFAULT_MODELS_DIR, "registry.json")

# Higher metric = better, except validation 'loss' kinds. We standardize on
# "higher is better" scores; callers convert loss -> score before proposing.


@dataclass
class CheckpointInfo:
    kind: str          # "vision" | "value" | "nextpiece" | "ranker"
    version: str
    path: str
    metric: float
    created: float


class ModelRegistry:
    def __init__(self, registry_path: str = REGISTRY_PATH):
        self.registry_path = registry_path
        os.makedirs(os.path.dirname(registry_path), exist_ok=True)
        self._data = self._load()

    def _load(self) -> dict:
        if os.path.exists(self.registry_path):
            with open(self.registry_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        return {"active": {}, "history": []}

    def _save(self) -> None:
        with open(self.registry_path, "w", encoding="utf-8") as fh:
            json.dump(self._data, fh, indent=2)

    def get_active(self, kind: str) -> Optional[CheckpointInfo]:
        d = self._data["active"].get(kind)
        return CheckpointInfo(**d) if d else None

    def active_metric(self, kind: str) -> Optional[float]:
        ci = self.get_active(kind)
        return ci.metric if ci else None

    def next_version(self, kind: str) -> str:
        n = sum(1 for h in self._data["history"] if h["kind"] == kind) + 1
        return f"{kind}_v{n}"

    def propose(self, kind: str, path: str, metric: float,
                min_improvement: float = 1e-6) -> tuple[bool, str]:
        """Activate the candidate iff it beats the active metric. Returns
        (activated, message). Always recorded in history for the Train tab."""
        version = self.next_version(kind)
        info = CheckpointInfo(kind=kind, version=version, path=path,
                              metric=float(metric), created=time.time())
        current = self.get_active(kind)
        activated = current is None or metric > current.metric + min_improvement
        record = {**asdict(info), "activated": activated,
                  "beat": current.metric if current else None}
        self._data["history"].append(record)
        if activated:
            self._data["active"][kind] = asdict(info)
            msg = (f"improved: {version} metric={metric:.4f}"
                   + (f" (was {current.metric:.4f})" if current else " (first model)"))
        else:
            msg = f"rejected: {version} metric={metric:.4f} <= active {current.metric:.4f}"
        self._save()
        return activated, msg

    def last_validation_message(self) -> str:
        if not self._data["history"]:
            return "no training yet"
        h = self._data["history"][-1]
        return ("improved" if h["activated"] else "rejected") + f" ({h['version']})"

    def summary(self) -> dict:
        return {kind: ci for kind, ci in self._data["active"].items()}
