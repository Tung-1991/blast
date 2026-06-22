"""Automatic local logging of rounds for later training.

SQLite index + JSON blobs under ``data/logs``. Everything is local; nothing is sent
anywhere. User corrections made in the Radar are flagged as high-quality verified
labels (the best training signal we have).
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(_ROOT, "data", "logs", "rounds.sqlite")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    session_id TEXT NOT NULL,
    round_index INTEGER NOT NULL,
    mode TEXT NOT NULL,
    board_json TEXT NOT NULL,
    pieces_json TEXT NOT NULL,
    user_corrected INTEGER NOT NULL DEFAULT 0,
    route_json TEXT,
    clears INTEGER DEFAULT 0,
    survived INTEGER DEFAULT 1,
    score INTEGER,
    confidence REAL,
    screenshot_ref TEXT,
    verified INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_session ON rounds(session_id);
CREATE INDEX IF NOT EXISTS idx_verified ON rounds(verified);
"""


@dataclass
class RoundRecord:
    session_id: str
    round_index: int
    mode: str
    board: list[list[int]]
    pieces: list[Optional[list[list[int]]]]  # one matrix per slot (None if absent)
    user_corrected: bool = False
    route: Optional[dict] = None
    clears: int = 0
    survived: bool = True
    score: Optional[int] = None
    confidence: Optional[float] = None
    screenshot_ref: Optional[str] = None
    verified: bool = False
    timestamp: float = field(default_factory=time.time)


class GameLogger:
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self.session_id = uuid.uuid4().hex[:12]
        self._round_index = 0

    def new_session(self) -> str:
        self.session_id = uuid.uuid4().hex[:12]
        self._round_index = 0
        return self.session_id

    def log_round(self, record: RoundRecord) -> int:
        cur = self._conn.execute(
            """INSERT INTO rounds
               (timestamp, session_id, round_index, mode, board_json, pieces_json,
                user_corrected, route_json, clears, survived, score, confidence,
                screenshot_ref, verified)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                record.timestamp, record.session_id, record.round_index, record.mode,
                json.dumps(record.board), json.dumps(record.pieces),
                int(record.user_corrected), json.dumps(record.route) if record.route else None,
                record.clears, int(record.survived), record.score, record.confidence,
                record.screenshot_ref, int(record.verified),
            ),
        )
        self._conn.commit()
        return cur.lastrowid

    def log_current(self, mode: str, board, pieces, route=None, **kw) -> int:
        """Convenience: auto-increments round index within the active session."""
        self._round_index += 1
        rec = RoundRecord(
            session_id=self.session_id, round_index=self._round_index, mode=mode,
            board=board, pieces=pieces, route=route, **kw,
        )
        return self.log_round(rec)

    # -- stats used by the Train tab --------------------------------------
    def count_rounds(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM rounds").fetchone()[0]

    def count_verified(self) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM rounds WHERE verified=1").fetchone()[0]

    def count_vision_samples(self) -> int:
        """Rounds with a screenshot reference = usable vision training samples."""
        return self._conn.execute(
            "SELECT COUNT(*) FROM rounds WHERE screenshot_ref IS NOT NULL").fetchone()[0]

    def iter_verified(self):
        cur = self._conn.execute(
            "SELECT board_json, pieces_json, route_json, clears, survived, score "
            "FROM rounds WHERE verified=1 ORDER BY id")
        for row in cur.fetchall():
            yield {
                "board": json.loads(row[0]),
                "pieces": json.loads(row[1]),
                "route": json.loads(row[2]) if row[2] else None,
                "clears": row[3], "survived": bool(row[4]), "score": row[5],
            }

    def close(self):
        self._conn.close()
