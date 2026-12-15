"""Experiment tracking: experiments, runs, parameters, metrics and artifacts."""

from __future__ import annotations

import math
import pickle
import shutil
import sqlite3
import uuid
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mlops_lab.db import Database, utc_now
from mlops_lab.errors import InvalidInputError
from mlops_lab.models import FAILED, FINISHED, RUNNING, Experiment, MetricPoint, Run

MODEL_FILE = "model.pkl"


class TrackingStore:
    def __init__(self, db: Database, artifact_root: Path) -> None:
        self._db = db
        self.artifact_root = artifact_root

    # -- experiments ---------------------------------------------------------

    def get_or_create_experiment(self, name: str) -> Experiment:
        name = name.strip()
        if not name:
            raise InvalidInputError("Experiment name must not be empty.")
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO experiments (name, created_at) VALUES (?, ?)",
                (name, utc_now()),
            )
            return _query_experiments(conn, "WHERE e.name = ?", (name,))[0]

    def get_experiment(self, experiment_id: int) -> Experiment | None:
        with self._db.connect() as conn:
            found = _query_experiments(conn, "WHERE e.id = ?", (experiment_id,))
        return found[0] if found else None

    def list_experiments(self) -> list[Experiment]:
        with self._db.connect() as conn:
            return _query_experiments(conn)

    # -- runs ----------------------------------------------------------------

    def create_run(self, experiment_id: int, name: str | None = None) -> Run:
        run_id = uuid.uuid4().hex
        run = Run(
            id=run_id,
            experiment_id=experiment_id,
            name=name or f"run-{run_id[:6]}",
            status=RUNNING,
            start_time=utc_now(),
            end_time=None,
        )
        with self._db.connect() as conn:
            conn.execute(
                "INSERT INTO runs (id, experiment_id, name, status, start_time)"
                " VALUES (?, ?, ?, ?, ?)",
                (run.id, run.experiment_id, run.name, run.status, run.start_time),
            )
        return run

    def finish_run(self, run_id: str, failed: bool = False) -> None:
        status = FAILED if failed else FINISHED
        with self._db.connect() as conn:
            conn.execute(
                "UPDATE runs SET status = ?, end_time = ? WHERE id = ?",
                (status, utc_now(), run_id),
            )

    def get_run(self, run_id: str) -> Run | None:
        with self._db.connect() as conn:
            rows = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchall()
            runs = self._hydrate(conn, rows)
        return runs[0] if runs else None

    def list_runs(self, experiment_id: int | None = None, limit: int = 500) -> list[Run]:
        """Newest runs first, optionally restricted to one experiment."""
        sql, args = "SELECT * FROM runs", []
        if experiment_id is not None:
            sql += " WHERE experiment_id = ?"
            args.append(experiment_id)
        sql += " ORDER BY start_time DESC, rowid DESC LIMIT ?"
        args.append(limit)
        with self._db.connect() as conn:
            return self._hydrate(conn, conn.execute(sql, args).fetchall())

    def count_runs(self) -> int:
        with self._db.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])

    @staticmethod
    def _hydrate(conn: sqlite3.Connection, rows: Sequence[sqlite3.Row]) -> list[Run]:
        """Attach params and the latest metric values to run rows (two queries in total)."""
        params: dict[str, dict[str, str]] = defaultdict(dict)
        metrics: dict[str, dict[str, float]] = defaultdict(dict)
        if rows:
            marks = ",".join("?" * len(rows))
            ids = [r["id"] for r in rows]
            for p in conn.execute(f"SELECT * FROM params WHERE run_id IN ({marks})", ids):
                params[p["run_id"]][p["key"]] = p["value"]
            latest = conn.execute(
                f"""
                SELECT m.run_id, m.key, m.value FROM metrics m
                JOIN (SELECT run_id, key, MAX(step) AS step FROM metrics
                      WHERE run_id IN ({marks}) GROUP BY run_id, key) last
                  ON m.run_id = last.run_id AND m.key = last.key AND m.step = last.step
                """,
                ids,
            )
            for m in latest:
                metrics[m["run_id"]][m["key"]] = m["value"]
        return [
            Run(
                id=r["id"],
                experiment_id=r["experiment_id"],
                name=r["name"],
                status=r["status"],
                start_time=r["start_time"],
                end_time=r["end_time"],
                params=params[r["id"]],
                metrics=metrics[r["id"]],
            )
            for r in rows
        ]

    # -- params and metrics --------------------------------------------------

    def log_param(self, run_id: str, key: str, value: Any) -> None:
        """Parameters are write-once: logging a different value for a key is an error."""
        key, text = _check_key(key), str(value)
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO params (run_id, key, value) VALUES (?, ?, ?)",
                (run_id, key, text),
            )
            stored = conn.execute(
                "SELECT value FROM params WHERE run_id = ? AND key = ?", (run_id, key)
            ).fetchone()[0]
        if stored != text:
            raise InvalidInputError(
                f"Param {key!r} is already set to {stored!r}; params cannot be changed."
            )

    def log_metric(self, run_id: str, key: str, value: float, step: int = 0) -> None:
        key, number = _check_key(key), float(value)
        if not math.isfinite(number):
            raise InvalidInputError(f"Metric {key!r} must be a finite number, got {value!r}.")
        with self._db.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO metrics (run_id, key, value, step, timestamp)"
                " VALUES (?, ?, ?, ?, ?)",
                (run_id, key, number, int(step), utc_now()),
            )

    def metric_history(self, run_id: str, key: str) -> list[MetricPoint]:
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT step, value, timestamp FROM metrics WHERE run_id = ? AND key = ?"
                " ORDER BY step",
                (run_id, key),
            ).fetchall()
        return [MetricPoint(r["step"], r["value"], r["timestamp"]) for r in rows]

    # -- artifacts -----------------------------------------------------------

    def log_artifact(self, run_id: str, local_path: str | Path, artifact_dir: str = "") -> str:
        """Copy a file into the run's artifact folder; returns its path inside the run."""
        source = Path(local_path)
        if not source.is_file():
            raise FileNotFoundError(f"No such file: {source}")
        relative = f"{artifact_dir.strip('/')}/{source.name}".lstrip("/")
        target = self.artifact_path(run_id, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return relative

    def log_model(self, run_id: str, model: object, name: str = "model") -> str:
        """Pickle a model into ``<name>/model.pkl``. Only load models you trust."""
        target = self.artifact_path(run_id, f"{name}/{MODEL_FILE}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            pickle.dump(model, fh)
        return name

    def list_artifacts(self, run_id: str) -> list[str]:
        folder = self.artifact_path(run_id, "")
        if not folder.is_dir():
            return []
        return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())

    def artifact_path(self, run_id: str, relative: str) -> Path:
        """Resolve a path inside a run's artifact folder, refusing anything that escapes it."""
        if not run_id.isalnum():
            raise InvalidInputError("Invalid run id.")
        base = (self.artifact_root / run_id).resolve()
        path = (base / relative).resolve()
        if path != base and base not in path.parents:
            raise InvalidInputError("Artifact path escapes the run folder.")
        return path


def _check_key(key: str) -> str:
    key = key.strip()
    if not key:
        raise InvalidInputError("Key must not be empty.")
    return key


def _query_experiments(
    conn: sqlite3.Connection, where: str = "", args: tuple[Any, ...] = ()
) -> list[Experiment]:
    rows = conn.execute(
        f"""
        SELECT e.id, e.name, e.created_at, COUNT(r.id) AS run_count
        FROM experiments e LEFT JOIN runs r ON r.experiment_id = e.id
        {where} GROUP BY e.id ORDER BY e.id DESC
        """,
        args,
    )
    return [Experiment(r["id"], r["name"], r["created_at"], r["run_count"]) for r in rows]
