import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class DailyBudget:
    """Caps paid LLM spend per UTC day. SQLite, so a restart does not reset it.

    Reserve the worst-case cost before a call, then settle to the real cost, so
    parallel requests cannot all pass the check and overspend together.
    """

    def __init__(self, db_path: Path, limit_usd: float):
        self.db_path = db_path
        self.limit_usd = limit_usd
        with closing(self._connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS spend (day TEXT PRIMARY KEY, usd REAL NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=10)

    def reserve(self, usd: float) -> bool:
        """Books `usd` against today, or returns False if that passes the limit."""
        day = _today()
        with closing(self._connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO spend VALUES (?, 0)", (day,))
            updated = db.execute(
                "UPDATE spend SET usd = usd + ? WHERE day = ? AND usd + ? <= ?",
                (usd, day, usd, self.limit_usd),
            )
            return updated.rowcount == 1

    def settle(self, reserved: float, actual: float) -> None:
        """Replaces a reservation with what the call really cost."""
        with closing(self._connect()) as db, db:
            db.execute(
                "UPDATE spend SET usd = MAX(0, usd + ?) WHERE day = ?",
                (actual - reserved, _today()),
            )

    def spent_today(self) -> float:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT usd FROM spend WHERE day = ?", (_today(),)
            ).fetchone()
        return row[0] if row else 0.0
