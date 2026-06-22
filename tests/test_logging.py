from logger import GameLogger, RoundRecord


def _board():
    return [[0] * 8 for _ in range(8)]


def test_log_and_count(tmp_path):
    db = str(tmp_path / "rounds.sqlite")
    lg = GameLogger(db)
    lg.log_current(mode="exact", board=_board(), pieces=[[[1]], None, None],
                   confidence=0.9, verified=True)
    lg.log_current(mode="exact", board=_board(), pieces=[None, None, None],
                   confidence=0.3, verified=False)
    assert lg.count_rounds() == 2
    assert lg.count_verified() == 1
    lg.close()


def test_round_index_increments_within_session(tmp_path):
    lg = GameLogger(str(tmp_path / "r.sqlite"))
    lg.log_current(mode="exact", board=_board(), pieces=[None, None, None])
    lg.log_current(mode="exact", board=_board(), pieces=[None, None, None])
    rows = list(lg._conn.execute("SELECT round_index FROM rounds ORDER BY id"))
    assert [r[0] for r in rows] == [1, 2]
    lg.close()


def test_iter_verified_only(tmp_path):
    lg = GameLogger(str(tmp_path / "r.sqlite"))
    lg.log_round(RoundRecord(session_id="s", round_index=1, mode="exact",
                             board=_board(), pieces=[None, None, None], verified=True))
    lg.log_round(RoundRecord(session_id="s", round_index=2, mode="exact",
                             board=_board(), pieces=[None, None, None], verified=False))
    got = list(lg.iter_verified())
    assert len(got) == 1
    lg.close()


def test_new_session_resets_index(tmp_path):
    lg = GameLogger(str(tmp_path / "r.sqlite"))
    lg.log_current(mode="exact", board=_board(), pieces=[None, None, None])
    lg.new_session()
    lg.log_current(mode="exact", board=_board(), pieces=[None, None, None])
    rows = list(lg._conn.execute("SELECT round_index FROM rounds ORDER BY id"))
    assert [r[0] for r in rows] == [1, 1]
    lg.close()
