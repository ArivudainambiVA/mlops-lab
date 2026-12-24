"""Experiment tracking: experiments, runs, parameters, metrics and artifacts."""

from __future__ import annotations

import json
import math
import pickle
import shutil
import sqlite3
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mlops_lab import audit
from mlops_lab.db import Database, utc_now
from mlops_lab.errors import InvalidInputError, NotFoundError
from mlops_lab.models import FAILED, FINISHED, RUNNING, Experiment, MetricPoint, Run
from mlops_lab.search import search_runs as filter_runs

MODEL_FILE = "model.pkl"
FLAVOR_FILE = "MLmodel.json"
ERROR_FILE = "error/traceback.txt"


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

    def find_experiment(self, name: str) -> Experiment | None:
        with self._db.connect() as conn:
            found = _query_experiments(conn, "WHERE e.name = ?", (name,))
        return found[0] if found else None

    def get_experiment(self, experiment_id: int) -> Experiment | None:
        with self._db.connect() as conn:
            found = _query_experiments(conn, "WHERE e.id = ?", (experiment_id,))
        return found[0] if found else None

    def list_experiments(self) -> list[Experiment]:
        with self._db.connect() as conn:
            return _query_experiments(conn)

    def rename_experiment(self, experiment_id: int, new_name: str) -> None:
        new_name = _check_key(new_name, "Experiment name")
        with self._db.connect() as conn:
            old = conn.execute("SELECT name FROM experiments WHERE id = ?", (experiment_id,))
            row = old.fetchone()
            if row is None:
                raise NotFoundError(f"Experiment {experiment_id} does not exist.")
            try:
                conn.execute(
                    "UPDATE experiments SET name = ? WHERE id = ?", (new_name, experiment_id)
                )
            except sqlite3.IntegrityError as exc:
                raise InvalidInputError(
                    f"An experiment named {new_name!r} already exists."
                ) from exc
            audit.record(conn, "rename_experiment", new_name, f"was {row['name']!r}")

    def set_experiment_tags(self, experiment_id: int, tags: Mapping[str, Any]) -> None:
        rows = [(experiment_id, _check_key(key), str(value)) for key, value in tags.items()]
        if self.get_experiment(experiment_id) is None:
            raise NotFoundError(f"Experiment {experiment_id} does not exist.")
        with self._db.connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO experiment_tags (experiment_id, key, value)"
                " VALUES (?, ?, ?)",
                rows,
            )

    # -- runs ----------------------------------------------------------------

    def create_run(
        self, experiment_id: int, name: str | None = None, parent_run_id: str | None = None
    ) -> Run:
        run_id = uuid.uuid4().hex
        run = Run(
            id=run_id,
            experiment_id=experiment_id,
            name=name or f"run-{run_id[:6]}",
            status=RUNNING,
            start_time=utc_now(),
            end_time=None,
            parent_run_id=parent_run_id,
        )
        with self._db.connect() as conn:
            conn.execute(
                "INSERT INTO runs (id, experiment_id, name, status, start_time, parent_run_id)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (run.id, run.experiment_id, run.name, run.status, run.start_time, parent_run_id),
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

    def list_runs(self, experiment_id: int | None = None, limit: int | None = 500) -> list[Run]:
        """Newest runs first, optionally for one experiment. ``limit=None`` returns all of them."""
        sql: list[str] = ["SELECT * FROM runs"]
        args: list[Any] = []
        if experiment_id is not None:
            sql.append("WHERE experiment_id = ?")
            args.append(experiment_id)
        sql.append("ORDER BY start_time DESC, rowid DESC")
        if limit is not None:
            sql.append("LIMIT ?")
            args.append(limit)
        with self._db.connect() as conn:
            return self._hydrate(conn, conn.execute(" ".join(sql), args).fetchall())

    def list_child_runs(self, parent_run_id: str) -> list[Run]:
        """Sweep trials or pipeline steps, in the order they were started."""
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs WHERE parent_run_id = ? ORDER BY start_time, rowid",
                (parent_run_id,),
            ).fetchall()
            return self._hydrate(conn, rows)

    def count_runs(self) -> int:
        with self._db.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])

    def delete_run(self, run_id: str) -> None:
        """Delete a run, its children, params, metrics and artifacts. Runs behind a registered
        model version cannot be deleted: register-then-delete would break ``models:/`` links."""
        with self._db.connect() as conn:
            if conn.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone() is None:
                raise NotFoundError(f"Run {run_id!r} does not exist.")
            deleted = self._delete_tree(conn, run_id)
            audit.record(conn, "delete_run", run_id, f"{len(deleted)} run(s) removed")
        for folder_id in deleted:
            shutil.rmtree(self.artifact_root / folder_id, ignore_errors=True)

    def _delete_tree(self, conn: sqlite3.Connection, run_id: str) -> list[str]:
        registered = conn.execute(
            "SELECT model_name, version FROM model_versions WHERE run_id = ? LIMIT 1", (run_id,)
        ).fetchone()
        if registered is not None:
            raise InvalidInputError(
                f"Run {run_id} is version {registered['version']} of model"
                f" {registered['model_name']!r}; remove it from the registry first."
            )
        deleted = [run_id]
        for child in conn.execute("SELECT id FROM runs WHERE parent_run_id = ?", (run_id,)):
            deleted += self._delete_tree(conn, child["id"])
        conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        return deleted

    def set_tags(self, run_id: str, tags: Mapping[str, Any]) -> None:
        """Tags are labels such as ``team=data``. Unlike params, they can change at any time."""
        rows = [(run_id, _check_key(key), str(value)) for key, value in tags.items()]
        with self._db.connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO run_tags (run_id, key, value) VALUES (?, ?, ?)", rows
            )

    def set_notes(self, run_id: str, notes: str) -> None:
        with self._db.connect() as conn:
            conn.execute("UPDATE runs SET notes = ? WHERE id = ?", (notes, run_id))

    def search_runs(
        self,
        filter_string: str = "",
        experiment: str | None = None,
        order_by: str | None = None,
        descending: bool = False,
        limit: int | None = 100,
    ) -> list[Run]:
        """Runs matching ``filter_string``, optionally within one experiment (see ``search``)."""
        experiment_id = None
        if experiment is not None:
            found = self.find_experiment(experiment)
            if found is None:
                raise NotFoundError(f"No experiment named {experiment!r}.")
            experiment_id = found.id
        runs = self.list_runs(experiment_id, limit=None)
        return filter_runs(runs, filter_string, order_by, descending, limit)

    @staticmethod
    def _hydrate(conn: sqlite3.Connection, rows: Sequence[sqlite3.Row]) -> list[Run]:
        """Attach params, tags and latest metrics to run rows, using a fixed number of queries."""
        params: dict[str, dict[str, str]] = defaultdict(dict)
        tags: dict[str, dict[str, str]] = defaultdict(dict)
        metrics: dict[str, dict[str, float]] = defaultdict(dict)
        if rows:
            marks = ",".join("?" * len(rows))
            ids = [r["id"] for r in rows]
            for p in conn.execute(f"SELECT * FROM params WHERE run_id IN ({marks})", ids):
                params[p["run_id"]][p["key"]] = p["value"]
            for t in conn.execute(f"SELECT * FROM run_tags WHERE run_id IN ({marks})", ids):
                tags[t["run_id"]][t["key"]] = t["value"]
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
                notes=r["notes"],
                params=params[r["id"]],
                tags=tags[r["id"]],
                metrics=metrics[r["id"]],
                parent_run_id=r["parent_run_id"],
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

    def log_text(self, run_id: str, text: str, artifact_file: str) -> str:
        """Save text as a file in the run's artifacts, e.g. ``notes/summary.md``."""
        if not artifact_file.strip("/"):
            raise InvalidInputError("Artifact file name must not be empty.")
        target = self.artifact_path(run_id, artifact_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return artifact_file

    def log_dict(self, run_id: str, data: Mapping[str, Any], artifact_file: str) -> str:
        """Save a dictionary as pretty JSON. Values JSON cannot hold are saved as text."""
        text = json.dumps(data, indent=2, sort_keys=True, default=str)
        return self.log_text(run_id, text + "\n", artifact_file)

    def log_model(
        self,
        run_id: str,
        model: object,
        name: str = "model",
        flavor: dict[str, Any] | None = None,
    ) -> str:
        """Pickle a model to ``<name>/model.pkl``, with a flavor file. Load only trusted models."""
        target = self.artifact_path(run_id, f"{name}/{MODEL_FILE}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            pickle.dump(model, fh)
        if flavor is not None:
            self.log_text(
                run_id, json.dumps(flavor, indent=2, default=str) + "\n", f"{name}/{FLAVOR_FILE}"
            )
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


def _check_key(key: str, label: str = "Key") -> str:
    key = key.strip()
    if not key:
        raise InvalidInputError(f"{label} must not be empty.")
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
    ).fetchall()
    tags: dict[int, dict[str, str]] = defaultdict(dict)
    if rows:
        marks = ",".join("?" * len(rows))
        for t in conn.execute(
            f"SELECT * FROM experiment_tags WHERE experiment_id IN ({marks})",
            [r["id"] for r in rows],
        ):
            tags[t["experiment_id"]][t["key"]] = t["value"]
    return [
        Experiment(r["id"], r["name"], r["created_at"], r["run_count"], tags=tags[r["id"]])
        for r in rows
    ]
