"""Self-play simulator: determinism + basic sanity (tiny, device-free, fast)."""
import random

from board_state import Shape
from heuristic import Heuristic, blend_config
from simulator import (
    board_from_cells,
    evaluate_policy,
    make_sampler,
    play_game,
)

# A small fixed piece set keeps the test fast and deterministic.
_SHAPES = [Shape.from_mask(m, source="t") for m in (
    [[1]], [[1, 1]], [[1, 1, 1]], [[1, 1], [1, 1]], [[1, 0], [1, 1]])]
_SAMPLER = make_sampler(_SHAPES)


def _scorer_for():
    fn = Heuristic(blend_config(0.0)).board_value
    return lambda board: fn


def test_board_from_cells():
    cells = [[0] * 8 for _ in range(8)]
    cells[0][0] = 1
    cells[7][7] = -1            # uncertain counts as empty
    bb = board_from_cells(cells)
    assert bb == 1               # only (0,0) set
    assert not (bb >> 63) & 1


def test_play_game_deterministic():
    a = play_game(_scorer_for(), _SAMPLER, random.Random(7), beam_width=8, max_rounds=40)
    b = play_game(_scorer_for(), _SAMPLER, random.Random(7), beam_width=8, max_rounds=40)
    assert (a.score, a.rounds, a.pieces_placed, a.died) == \
           (b.score, b.rounds, b.pieces_placed, b.died)


def test_play_game_produces_progress():
    g = play_game(_scorer_for(), _SAMPLER, random.Random(1), beam_width=8, max_rounds=40)
    assert g.pieces_placed > 0
    assert g.score > 0


def test_evaluate_policy_aggregates():
    stats = evaluate_policy("x", _scorer_for(), _SAMPLER, seeds=[1, 2, 3],
                            seed_boards=[0], beam_width=8, max_rounds=30)
    assert stats.games == 3
    assert stats.avg_pieces > 0
    assert 0.0 <= stats.death_rate <= 1.0
