import hashlib
import os
import re
import sqlite3
from typing import Optional


def normalize_fingerprint(
    clip_id: str,
    url: str = "",
    creator_name: str = "",
    stream_name: str = "",
) -> str:
    """Builds a stable secondary fingerprint so slug/URL variants still deduplicate."""
    slug_match = re.search(r"(?:clips\.twitch\.tv/|/clip/)([A-Za-z0-9_-]+)", url or "")
    slug = (slug_match.group(1) if slug_match else clip_id or "").strip().lower()
    creator = re.sub(r"[^a-z0-9]+", "", (creator_name or "").lower())
    title = re.sub(r"[^a-z0-9]+", "", (stream_name or "").lower())[:40]
    raw = f"{slug}|{creator}|{title}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class StateDB:
    def __init__(self, db_path: str = "data/state.sqlite3"):
        self.db_path = db_path
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        self.conn = sqlite3.connect(self.db_path, timeout=30.0)
        self.conn.execute("PRAGMA journal_mode=DELETE;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self.conn.execute("PRAGMA temp_store=MEMORY;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS processed_clips (
                clip_id TEXT PRIMARY KEY,
                fingerprint TEXT,
                creator_name TEXT,
                stream_name TEXT,
                view_count INTEGER DEFAULT 0,
                status TEXT,
                score REAL DEFAULT 0.0,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cols = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info(processed_clips)").fetchall()
        }
        if "fingerprint" not in cols:
            self.conn.execute("ALTER TABLE processed_clips ADD COLUMN fingerprint TEXT")
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_processed_fingerprint ON processed_clips(fingerprint)"
        )
        self.conn.commit()

    def is_clip_processed(
        self,
        clip_id: str,
        url: str = "",
        creator_name: str = "",
        stream_name: str = "",
    ) -> bool:
        cid = (clip_id or "").strip()
        if cid:
            row = self.conn.execute(
                "SELECT 1 FROM processed_clips WHERE clip_id = ? LIMIT 1",
                (cid,),
            ).fetchone()
            if row:
                return True

        fp = normalize_fingerprint(cid, url, creator_name, stream_name)
        if fp:
            row = self.conn.execute(
                "SELECT 1 FROM processed_clips WHERE fingerprint = ? LIMIT 1",
                (fp,),
            ).fetchone()
            if row:
                return True
        return False

    def mark_clip(
        self,
        clip_id: str,
        creator_name: str,
        stream_name: str,
        view_count: int,
        status: str,
        score: float = 0.0,
        url: str = "",
    ) -> None:
        cid = (clip_id or "").strip()
        if not cid:
            return
        fp = normalize_fingerprint(cid, url, creator_name, stream_name)
        self.conn.execute(
            """
            INSERT INTO processed_clips (
                clip_id, fingerprint, creator_name, stream_name, view_count, status, score, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(clip_id) DO UPDATE SET
                fingerprint = COALESCE(excluded.fingerprint, processed_clips.fingerprint),
                creator_name = excluded.creator_name,
                stream_name = excluded.stream_name,
                view_count = MAX(processed_clips.view_count, excluded.view_count),
                status = excluded.status,
                score = MAX(processed_clips.score, excluded.score),
                updated_at = CURRENT_TIMESTAMP
            """,
            (cid, fp, creator_name, stream_name, int(view_count), status, float(score)),
        )
        self.conn.commit()

    def count_clips(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM processed_clips").fetchone()
        return int(row[0]) if row else 0

    def flush_and_close(self) -> None:
        try:
            self.conn.commit()
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except Exception:
            pass
        try:
            self.conn.close()
        except Exception:
            pass

    def close(self) -> None:
        self.flush_and_close()
