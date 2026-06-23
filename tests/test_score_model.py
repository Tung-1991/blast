"""Score model: combo streak grows then resets; simultaneous multi-line ≫ sequential."""
from score_model import DEFAULT_SCORE, ScoreConfig, line_points, step_score


def test_place_only_no_clear_resets_combo():
    pts, combo = step_score(combo=3, lines=0, cells_placed=4)
    assert pts == 4.0           # 4 cells * place_pt(1)
    assert combo == 0           # a non-clearing placement breaks the streak


def test_multiline_is_superlinear():
    # one 4-line nuke must beat four separate single-line clears (same total lines)
    nuke = line_points(4)
    four_singles = 4 * line_points(1)
    assert nuke > four_singles
    assert line_points(2) > 2 * line_points(1)


def test_combo_multiplier_grows():
    cfg = ScoreConfig(place_pt=0, line_base=10, combo_step=0.5)
    p1, c1 = step_score(0, 1, 0, cfg)      # first clear: mult 1.0
    p2, c2 = step_score(c1, 1, 0, cfg)     # second consecutive: mult 1.5
    p3, c3 = step_score(c2, 1, 0, cfg)     # third: mult 2.0
    assert (c1, c2, c3) == (1, 2, 3)
    assert p1 == 10 and p2 == 15 and p3 == 20


def test_from_dict_defaults_and_override():
    assert ScoreConfig.from_dict(None) == DEFAULT_SCORE
    c = ScoreConfig.from_dict({"line_base": 20})
    assert c.line_base == 20 and c.place_pt == 1.0
