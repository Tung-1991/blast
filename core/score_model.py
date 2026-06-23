"""Block Blast score model (combo-aware).

The real game rewards two things the old engine was blind to:
  * **simultaneous multi-line clears** — clearing L lines at once is worth far more than
    L separate single clears (super-linear), and
  * **combo streaks** — clearing on consecutive placements keeps a rising multiplier;
    a placement that clears nothing breaks the streak.

This module is the single source of truth for "how many points did that placement earn".
The solver uses it as its clear reward, the simulator uses it to score self-play games,
and (Phase C) it is calibrated against OCR'd real scores. Constants live in
``config/settings.json`` under ``scoring`` so they can be tuned without code changes.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScoreConfig:
    place_pt: float = 1.0      # points per placed cell
    line_base: float = 10.0    # base points per cleared line
    combo_step: float = 0.5    # each consecutive clearing-placement adds this to the mult

    @staticmethod
    def from_dict(d: dict | None) -> "ScoreConfig":
        d = d or {}
        return ScoreConfig(
            place_pt=float(d.get("place_pt", 1.0)),
            line_base=float(d.get("line_base", 10.0)),
            combo_step=float(d.get("combo_step", 0.5)),
        )


DEFAULT_SCORE = ScoreConfig()


def line_points(lines: int, cfg: ScoreConfig = DEFAULT_SCORE) -> float:
    """Super-linear in the number of lines cleared at once (triangular):
    1->1x, 2->3x, 3->6x, 4->10x of ``line_base``. A 4-line nuke ≫ four 1-line clears."""
    if lines <= 0:
        return 0.0
    return cfg.line_base * (lines * (lines + 1) / 2.0)


def step_score(combo: int, lines: int, cells_placed: int,
               cfg: ScoreConfig = DEFAULT_SCORE) -> tuple[float, int]:
    """Points for one placement + the updated combo counter.

    ``combo`` is the number of consecutive prior placements that each cleared ≥1 line.
    Returns ``(points, new_combo)``. A clearing placement bumps the combo and earns the
    streak multiplier ``1 + combo_step*(new_combo-1)``; a non-clearing placement resets it.
    """
    points = cfg.place_pt * cells_placed
    if lines > 0:
        new_combo = combo + 1
        points += line_points(lines, cfg) * (1.0 + cfg.combo_step * (new_combo - 1))
        return points, new_combo
    return points, 0
