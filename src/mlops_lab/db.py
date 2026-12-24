"""SQLite access: one shared connection per process, guarded by a lock. SQLite itself
makes it safe for the SDK and the UI server (separate processes) to share the file."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

# Each migration is applied once, in order. The number of migrations applied so far is stored
# in SQLite's ``user_version``. Never edit a released migration: add a new one at the end.
MIGRATIONS: tuple[tuple[str, ...], ...] = (
    # 1: the first schema (version 0.1.0).
    (
        """
        CREATE TABLE IF NOT EXISTS experiments (
            id          INTEGER PRIMARY KEY,
            name        TEXT NOT NULL UNIQUE,
            created_at  TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS runs (
            id             TEXT PRIMARY KEY,
            experiment_id  INTEGER NOT NULL REFERENCES experiments(id),
            name           TEXT NOT NULL,
            status         TEXT NOT NULL,
            start_time     TEXT NOT NULL,
            end_time       TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS params (
            run_id  TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            key     TEXT NOT NULL,
            value   TEXT NOT NULL,
            PRIMARY KEY (run_id, key)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS metrics (
            run_id     TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            key        TEXT NOT NULL,
            value      REAL NOT NULL,
            step       INTEGER NOT NULL,
            timestamp  TEXT NOT NULL,
            PRIMARY KEY (run_id, key, step)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS registered_models (
            name         TEXT PRIMARY KEY,
            description  TEXT NOT NULL DEFAULT '',
            created_at   TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS model_versions (
            model_name  TEXT NOT NULL REFERENCES registered_models(name) ON DELETE CASCADE,
            version     INTEGER NOT NULL,
            source      TEXT NOT NULL,
            run_id      TEXT NOT NULL,
            created_at  TEXT NOT NULL,
            PRIMARY KEY (model_name, version)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS model_aliases (
            model_name  TEXT NOT NULL,
            alias       TEXT NOT NULL,
            version     INTEGER NOT NULL,
            PRIMARY KEY (model_name, alias),
            FOREIGN KEY (model_name, version)
                REFERENCES model_versions(model_name, version) ON DELETE CASCADE
        )
        """,
    ),
    # 2: tags and notes, for finding and describing runs and experiments.
    (
        "ALTER TABLE runs ADD COLUMN notes TEXT NOT NULL DEFAULT ''",
        """
        CREATE TABLE IF NOT EXISTS run_tags (
            run_id  TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            key     TEXT NOT NULL,
            value   TEXT NOT NULL,
            PRIMARY KEY (run_id, key)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS experiment_tags (
            experiment_id  INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
            key            TEXT NOT NULL,
            value          TEXT NOT NULL,
            PRIMARY KEY (experiment_id, key)
        )
        """,
    ),
    # 3: parent runs (sweeps and pipelines), datasets, features, predictions, prompts, traces,
    # the audit log and the pipeline step cache.
    (
        "ALTER TABLE runs ADD COLUMN parent_run_id TEXT REFERENCES runs(id)",
        """
        CREATE TABLE IF NOT EXISTS run_inputs (
            run_id   TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            dataset  TEXT NOT NULL,
            sha256   TEXT NOT NULL,
            PRIMARY KEY (run_id, dataset)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS datasets (
            name        TEXT PRIMARY KEY,
            sha256      TEXT NOT NULL,
            row_count   INTEGER NOT NULL,
            columns     TEXT NOT NULL,
            source      TEXT NOT NULL,
            created_at  TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS feature_rows (
            feature_group  TEXT NOT NULL,
            entity_key     TEXT NOT NULL,
            event_time     TEXT NOT NULL,
            values_json    TEXT NOT NULL,
            PRIMARY KEY (feature_group, entity_key, event_time)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY,
            model_name  TEXT NOT NULL,
            version     INTEGER NOT NULL,
            inputs      TEXT NOT NULL,
            outputs     TEXT NOT NULL,
            latency_ms  REAL NOT NULL,
            created_at  TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS prompts (
            name        TEXT NOT NULL,
            version     INTEGER NOT NULL,
            template    TEXT NOT NULL,
            created_at  TEXT NOT NULL,
            PRIMARY KEY (name, version)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS traces (
            id          INTEGER PRIMARY KEY,
            run_id      TEXT,
            name        TEXT NOT NULL,
            prompt      TEXT NOT NULL,
            response    TEXT NOT NULL,
            latency_ms  REAL NOT NULL,
            created_at  TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS audit_log (
            id          INTEGER PRIMARY KEY,
            action      TEXT NOT NULL,
            target      TEXT NOT NULL,
            detail      TEXT NOT NULL,
            created_at  TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS step_cache (
            cache_key   TEXT PRIMARY KEY,
            artifact    TEXT NOT NULL,
            created_at  TEXT NOT NULL
        )
        """,
    ),
)

# Children before parents, so foreign keys are never violated.
_TABLES_TO_CLEAR = (
    "model_aliases",
    "model_versions",
    "registered_models",
    "metrics",
    "params",
    "run_tags",
    "run_inputs",
    "runs",
    "experiment_tags",
    "experiments",
    "datasets",
    "feature_rows",
    "predictions",
    "prompts",
    "traces",
    "audit_log",
    "step_cache",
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
        self._migrate()

    def _migrate(self) -> None:
        """Apply the migrations this database has not seen yet, one transaction each."""
        newest = len(MIGRATIONS)
        if self._schema_version() > newest:
            raise RuntimeError(
                f"{self.path} was written by a newer mlops-lab (schema {self._schema_version()}); "
                f"this version understands schema {newest}. Please upgrade mlops-lab."
            )
        for number, statements in enumerate(MIGRATIONS, start=1):
            # BEGIN IMMEDIATE takes the write lock first, so two processes cannot both migrate.
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if self._schema_version() < number:
                    for statement in statements:
                        self._conn.execute(statement)
                    self._conn.execute(f"PRAGMA user_version = {number}")
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def _schema_version(self) -> int:
        return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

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
