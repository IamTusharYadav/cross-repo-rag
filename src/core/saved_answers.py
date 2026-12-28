import hashlib
import json
import logging
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from src.core.config import settings

logger = logging.getLogger(__name__)

MAX_SAVED = 2000
KEEP_SECONDS = 30 * 24 * 3600


def _version() -> str:
    """Changes with any backend code, so old answers never hide an improvement."""
    # ponytail: re-indexing into the same collection isn't noticed; delete the file after one.
    digest = hashlib.sha256(
        f"{settings.COLLECTION_NAME} {settings.LLM_MAX_PROMPT_TOKENS}".encode()
    )
    for file in sorted(Path(__file__).resolve().parents[1].rglob("*.py")):
        digest.update(file.read_bytes())
    return digest.hexdigest()


class SavedAnswers:
    """AI replies already paid for. SQLite, so a restart does not pay for them again.

    Questions are kept only as a hash: visitors may type private details. Any database
    problem means the question is paid for as usual, never an error for the visitor.
    """

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.version = _version()
        self._run(
            "CREATE TABLE IF NOT EXISTS saved (key TEXT PRIMARY KEY, version TEXT, saved_at REAL, value TEXT)"
        )
        self._run("DELETE FROM saved WHERE version != ?", self.version)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5)

    def _run(self, sql: str, *values: Any) -> list:
        try:
            with closing(self._connect()) as db, db:
                return db.execute(sql, values).fetchall()
        except sqlite3.Error as e:
            logger.warning(f"Saved answers unavailable: {e}")
            return []

    def _key(self, kind: str, question: str) -> str:
        same = " ".join(question.lower().split()).rstrip("?!. ")
        return hashlib.sha256(f"{self.version} {kind} {same}".encode()).hexdigest()

    def get(self, kind: str, question: str) -> Any:
        rows = self._run(
            "SELECT value FROM saved WHERE key = ? AND saved_at > ?",
            self._key(kind, question),
            time.time() - KEEP_SECONDS,
        )
        return json.loads(rows[0][0]) if rows else None

    def put(self, kind: str, question: str, value: Any) -> None:
        self._run(
            "INSERT OR REPLACE INTO saved VALUES (?, ?, ?, ?)",
            self._key(kind, question),
            self.version,
            time.time(),
            json.dumps(value),
        )
        self._run(
            "DELETE FROM saved WHERE key NOT IN (SELECT key FROM saved ORDER BY saved_at DESC, rowid DESC LIMIT ?)",
            MAX_SAVED,
        )
