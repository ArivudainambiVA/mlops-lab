"""Move a whole workspace between machines as one zip file: database, artifacts, datasets and
pipeline cache. The archive is checked on import so that it cannot write outside the folder."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import mlops_lab
from mlops_lab.datasets import DATASETS_DIR
from mlops_lab.db import MIGRATIONS
from mlops_lab.errors import InvalidInputError
from mlops_lab.workspace import ARTIFACTS_DIR, DB_FILE, Workspace

CACHE_DIR = "cache"
MANIFEST = "manifest.json"


def export_workspace(workspace: Workspace, destination: str | Path) -> int:
    """Write the workspace to a zip file. Returns the number of files written."""
    with workspace.db.connect() as conn:  # fold the write-ahead log into the database file
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    manifest = {"mlops_lab": mlops_lab.__version__, "schema": len(MIGRATIONS)}
    count = 0
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(MANIFEST, json.dumps(manifest, indent=2))
        for name in (DB_FILE, ARTIFACTS_DIR, DATASETS_DIR, CACHE_DIR):
            source = workspace.home / name
            files = (
                [source]
                if source.is_file()
                else sorted(p for p in source.rglob("*") if p.is_file())
                if source.is_dir()
                else []
            )
            for path in files:
                archive.write(path, path.relative_to(workspace.home).as_posix())
                count += 1
    return count + 1


def import_workspace(archive_path: str | Path, home: str | Path, force: bool = False) -> int:
    """Unpack an exported workspace into ``home``. Refuses to overwrite data unless ``force``."""
    target_home = Path(home).expanduser().resolve()
    existing = target_home / DB_FILE
    if existing.exists() and not force:
        raise InvalidInputError(f"{target_home} already has data. Use --force to replace it.")
    with zipfile.ZipFile(archive_path) as archive:
        if MANIFEST not in archive.namelist():
            raise InvalidInputError("Not an mlops-lab export: manifest.json is missing.")
        for member in archive.namelist():
            destination = (target_home / member).resolve()
            if target_home not in destination.parents:
                raise InvalidInputError(f"Refusing to unpack {member!r} outside the workspace.")
        if existing.exists():
            for leftover in (DB_FILE, f"{DB_FILE}-wal", f"{DB_FILE}-shm"):
                (target_home / leftover).unlink(missing_ok=True)
        count = 0
        for member in archive.namelist():
            if member == MANIFEST:
                continue
            destination = (target_home / member).resolve()
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(member))
            count += 1
    return count
