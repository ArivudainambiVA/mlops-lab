"""SQLite access: one shared connection per process, guarded by a lock. SQLite itself
makes it safe for the SDK and the UI server (separate processes) to share the file."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id             TEXT PRIMARY KEY,
    experiment_id  INTEGER NOT NULL REFERENCES experiments(id),
    name           TEXT NOT NULL,
    status         TEXT NOT NULL,
    start_time     TEXT NOT NULL,
    end_time       TEXT
);

CREATE TABLE IF NOT EXISTS params (
    run_id  TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    key     TEXT NOT NULL,
    value   TEXT NOT NULL,
    PRIMARY KEY (run_id, key)
);

CREATE TABLE IF NOT EXISTS metrics (
    run_id     TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    key        TEXT NOT NULL,
    value      REAL NOT NULL,
    step       INTEGER NOT NULL,
    timestamp  TEXT NOT NULL,
    PRIMARY KEY (run_id, key, step)
);

CREATE TABLE IF NOT EXISTS registered_models (
    name         TEXT PRIMARY KEY,
    description  TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
    model_name  TEXT NOT NULL REFERENCES registered_models(name) ON DELETE CASCADE,
    version     INTEGER NOT NULL,
    source      TEXT NOT NULL,
    run_id      TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (model_name, version)
);

CREATE TABLE IF NOT EXISTS model_aliases (
    model_name  TEXT NOT NULL,
    alias       TEXT NOT NULL,
    version     INTEGER NOT NULL,
    PRIMARY KEY (model_name, alias),
    FOREIGN KEY (model_name, version)
        REFERENCES model_versions(model_name, version) ON DELETE CASCADE
);
"""


# Children before parents, so foreign keys are never violated.
_TABLES_TO_CLEAR = (
    "model_aliases",
    "model_versions",
    "registered_models",
    "metrics",
    "params",
    "runs",
    "experiments",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # A long-lived connection is ~500x faster than reconnecting per operation: closing
        # the last connection to a WAL database forces a checkpoint every time.
        self._conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")  # safe in WAL mode
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield the connection; commit on success and roll back on error.

        Finish reading results inside the ``with`` block: the lock is released at its end.
        """
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def clear(self) -> None:
        """Delete every row, keeping the file and schema."""
        with self.connect() as conn:
            for table in _TABLES_TO_CLEAR:
                conn.execute(f"DELETE FROM {table}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()
