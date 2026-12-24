"""Move a whole workspace between machines as one zip file: database, artifacts, datasets and
pipeline cache. The archive is checked on import so that it cannot write outside the folder."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import mlops_lab
from mlops_lab.db import MIGRATIONS
from mlops_lab.errors import InvalidInputError, NotFoundError
from mlops_lab.workspace import DATA_DIRS, DB_FILE, Workspace

MANIFEST = "manifest.json"


def export_workspace(workspace: Workspace, destination: str | Path) -> int:
    """Write the workspace to a zip file. Returns the number of files written."""
    with workspace.db.connect() as conn:  # fold the write-ahead log into the database file
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    manifest = {"mlops_lab": mlops_lab.__version__, "schema": len(MIGRATIONS)}
    count = 0
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(MANIFEST, json.dumps(manifest, indent=2))
        for name in (DB_FILE, *DATA_DIRS):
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
    if not Path(archive_path).is_file():
        raise NotFoundError(f"No such file: {archive_path}")
    if not zipfile.is_zipfile(archive_path):
        raise InvalidInputError(f"{archive_path} is not a zip file.")
    with zipfile.ZipFile(archive_path) as archive:
        if MANIFEST not in archive.namelist():
            raise InvalidInputError("Not an mlops-lab export: manifest.json is missing.")
        for member in archive.namelist():
            destination = (target_home / member).resolve()
            if target_home not in destination.parents:
                raise InvalidInputError(f"Refusing to unpack {member!r} outside the workspace.")
        damaged = archive.testzip()  # check before anything is deleted
        if damaged is not None:
            raise InvalidInputError(f"The archive is damaged: cannot read {damaged!r}.")
        if existing.exists():
            for leftover in (DB_FILE, f"{DB_FILE}-wal", f"{DB_FILE}-shm"):
                (target_home / leftover).unlink(missing_ok=True)
            for name in DATA_DIRS:
                shutil.rmtree(target_home / name, ignore_errors=True)
        count = 0
        for member in archive.namelist():
            if member == MANIFEST:
                continue
            destination = (target_home / member).resolve()
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(member))
            count += 1
    return count
