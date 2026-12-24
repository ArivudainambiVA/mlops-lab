"""Model registry: named models with numbered versions and movable aliases."""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from mlops_lab import audit
from mlops_lab.db import Database, utc_now
from mlops_lab.errors import InvalidInputError, NotFoundError
from mlops_lab.models import ModelVersion, RegisteredModel
from mlops_lab.tracking import FLAVOR_FILE, MODEL_FILE, TrackingStore

_RUN_URI = re.compile(r"^runs:/(?P<run_id>[0-9a-f]{32})/(?P<path>[\w./ -]+)$")
_MODEL_URI = re.compile(r"^models:/(?P<name>[^/@]+)(?:/(?P<version>\d+)|@(?P<alias>[\w.-]+))$")
_NAME = re.compile(r"^[\w.-]{1,64}$")


class ModelRegistry:
    def __init__(self, db: Database, tracking: TrackingStore) -> None:
        self._db = db
        self._tracking = tracking

    def register(self, name: str, source: str, description: str = "") -> ModelVersion:
        """Create the next version of ``name`` from a ``runs:/<run_id>/<model>`` URI."""
        _check_name(name, "Model name")
        run_id, path = _parse_run_uri(source)
        if not self._tracking.artifact_path(run_id, f"{path}/{MODEL_FILE}").is_file():
            raise NotFoundError(f"No logged model found at {source!r}.")
        with self._db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")  # serialise version numbering across processes
            conn.execute(
                "INSERT OR IGNORE INTO registered_models (name, description, created_at)"
                " VALUES (?, ?, ?)",
                (name, description, utc_now()),
            )
            version = conn.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM model_versions WHERE model_name = ?",
                (name,),
            ).fetchone()[0]
            created_at = utc_now()
            conn.execute(
                "INSERT INTO model_versions (model_name, version, source, run_id, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (name, version, source, run_id, created_at),
            )
            audit.record(conn, "register_model", f"{name} v{version}", source)
        return ModelVersion(name, version, source, run_id, created_at)

    def list_models(self) -> list[RegisteredModel]:
        with self._db.connect() as conn:
            return self._load(conn)

    def get_model(self, name: str) -> RegisteredModel | None:
        with self._db.connect() as conn:
            found = self._load(conn, name)
        return found[0] if found else None

    def set_description(self, name: str, description: str) -> None:
        with self._db.connect() as conn:
            changed = conn.execute(
                "UPDATE registered_models SET description = ? WHERE name = ?",
                (description.strip(), name),
            ).rowcount
            if not changed:
                raise NotFoundError(f"No registered model named {name!r}.")
            audit.record(conn, "describe_model", name)

    def set_alias(self, name: str, alias: str, version: int) -> None:
        """Point ``alias`` at ``version``, moving it if it already exists."""
        _check_name(alias, "Alias")
        with self._db.connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM model_versions WHERE model_name = ? AND version = ?",
                (name, version),
            ).fetchone()
            if exists is None:
                raise NotFoundError(f"Model {name!r} has no version {version}.")
            conn.execute(
                "INSERT OR REPLACE INTO model_aliases (model_name, alias, version)"
                " VALUES (?, ?, ?)",
                (name, alias, version),
            )
            audit.record(conn, "set_alias", f"{name}@{alias}", f"version {version}")

    def delete_alias(self, name: str, alias: str) -> None:
        with self._db.connect() as conn:
            conn.execute(
                "DELETE FROM model_aliases WHERE model_name = ? AND alias = ?", (name, alias)
            )
            audit.record(conn, "delete_alias", f"{name}@{alias}")

    def resolve_model_file(self, uri: str) -> Path:
        """Turn a ``models:/`` or ``runs:/`` URI into the path of the pickled model."""
        match = _MODEL_URI.match(uri)
        if match is None:
            run_id, path = _parse_run_uri(uri)
        else:
            version = self._resolve_version(match["name"], match["version"], match["alias"])
            run_id, path = _parse_run_uri(version.source)
        file = self._tracking.artifact_path(run_id, f"{path}/{MODEL_FILE}")
        if not file.is_file():
            raise NotFoundError(f"Model file for {uri!r} is missing: {file}")
        return file

    def resolve_version(self, uri: str) -> ModelVersion | None:
        """The registered version behind a ``models:/`` URI, or None for a ``runs:/`` URI."""
        match = _MODEL_URI.match(uri)
        if match is None:
            return None
        return self._resolve_version(match["name"], match["version"], match["alias"])

    def flavor(self, uri: str) -> dict[str, Any] | None:
        """The ``MLmodel.json`` saved with the model, if there is one."""
        import json

        flavor_file = self.resolve_model_file(uri).with_name(FLAVOR_FILE)
        if not flavor_file.is_file():
            return None
        return json.loads(flavor_file.read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    def lineage(self, name: str, version: int) -> dict[str, Any]:
        """Where a model version came from and how it is used: its run, metrics and aliases."""
        model = self.get_model(name)
        if model is None:
            raise NotFoundError(f"No registered model named {name!r}.")
        found = [v for v in model.versions if v.version == version]
        if not found:
            raise NotFoundError(f"Model {name!r} has no version {version}.")
        item = found[0]
        run = self._tracking.get_run(item.run_id)
        with self._db.connect() as conn:
            served = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE model_name = ? AND version = ?",
                (name, version),
            ).fetchone()[0]
        return {
            "model": name,
            "version": version,
            "source": item.source,
            "aliases": list(item.aliases),
            "run": None
            if run is None
            else {
                "id": run.id,
                "name": run.name,
                "params": run.params,
                "metrics": run.metrics,
            },
            "predictions_served": int(served),
        }

    def _resolve_version(self, name: str, version: str | None, alias: str | None) -> ModelVersion:
        model = self.get_model(name)
        if model is None:
            raise NotFoundError(f"No registered model named {name!r}.")
        for candidate in model.versions:
            if (version and candidate.version == int(version)) or (
                alias and alias in candidate.aliases
            ):
                return candidate
        raise NotFoundError(f"Model {name!r} has no version or alias {version or alias!r}.")

    @staticmethod
    def _load(conn: sqlite3.Connection, name: str | None = None) -> list[RegisteredModel]:
        """Load models with their versions (newest first) and aliases in three queries."""
        where, args = ("WHERE model_name = ?", (name,)) if name else ("", ())
        aliases: dict[tuple[str, int], list[str]] = defaultdict(list)
        for a in conn.execute(f"SELECT * FROM model_aliases {where} ORDER BY alias", args):
            aliases[(a["model_name"], a["version"])].append(a["alias"])
        versions: dict[str, list[ModelVersion]] = defaultdict(list)
        for v in conn.execute(f"SELECT * FROM model_versions {where} ORDER BY version DESC", args):
            versions[v["model_name"]].append(
                ModelVersion(
                    model_name=v["model_name"],
                    version=v["version"],
                    source=v["source"],
                    run_id=v["run_id"],
                    created_at=v["created_at"],
                    aliases=tuple(aliases[(v["model_name"], v["version"])]),
                )
            )
        where_models = "WHERE name = ?" if name else ""
        rows = conn.execute(
            f"SELECT * FROM registered_models {where_models} ORDER BY created_at DESC, name", args
        )
        return [
            RegisteredModel(
                r["name"], r["description"], r["created_at"], tuple(versions[r["name"]])
            )
            for r in rows
        ]


def _parse_run_uri(uri: str) -> tuple[str, str]:
    match = _RUN_URI.match(uri)
    if match is None or ".." in match["path"].split("/"):
        raise InvalidInputError(f"Expected a URI like 'runs:/<run_id>/<model>', got {uri!r}.")
    return match["run_id"], match["path"]


def _check_name(value: str, label: str) -> None:
    if not _NAME.match(value):
        raise InvalidInputError(
            f"{label} must be 1-64 letters, digits, '.', '_' or '-': {value!r}."
        )
