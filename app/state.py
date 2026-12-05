import os
import sqlite3
from datetime import datetime, timezone


class StateDB:
    def __init__(self, db_path: str = "data/state.sqlite3"):
        parent_dir = os.path.dirname(db_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        self.conn = sqlite3.connect(db_path, timeout=30.0)
        self._init_tables()

    def _init_tables(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS processed_clips (
                    clip_id TEXT PRIMARY KEY,
                    broadcaster_name TEXT,
                    title TEXT,
                    view_count INTEGER,
                    status TEXT,
                    gemini_score REAL,
                    processed_at TEXT
                )
                """
            )

    def is_clip_processed(self, clip_id: str) -> bool:
        try:
            cur = self.conn.execute(
                "SELECT 1 FROM processed_clips WHERE clip_id = ? LIMIT 1",
                (clip_id,),
            )
            return cur.fetchone() is not None
        except Exception:
            return False

    def mark_clip(
        self,
        clip_id: str,
        broadcaster_name: str,
        title: str,
        view_count: int,
        status: str,
        gemini_score: float = 0.0,
    ) -> None:
        try:
            with self.conn:
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO processed_clips
                    (clip_id, broadcaster_name, title, view_count, status, gemini_score, processed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clip_id,
                        broadcaster_name,
                        title,
                        int(view_count),
                        status,
                        float(gemini_score),
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
        except Exception:
            pass

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
