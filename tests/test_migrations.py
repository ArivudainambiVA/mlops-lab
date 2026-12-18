from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from mlops_lab.db import MIGRATIONS, Database


def _schema_version(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def test_new_database_gets_the_latest_schema(tmp_path: Path) -> None:
    path = tmp_path / "new.db"
    Database(path).close()
    assert _schema_version(path) == len(MIGRATIONS)


def test_opening_a_database_twice_does_not_migrate_again(tmp_path: Path) -> None:
    path = tmp_path / "twice.db"
    Database(path).close()
    Database(path).close()  # an ALTER TABLE run twice would fail here
    assert _schema_version(path) == len(MIGRATIONS)


def test_version_one_database_is_upgraded_and_keeps_its_data(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    for statement in MIGRATIONS[0]:
        conn.execute(statement)
    conn.execute("INSERT INTO experiments (name, created_at) VALUES ('old', '2024-01-01')")
    conn.execute("PRAGMA user_version = 1")
    conn.commit()
    conn.close()

    database = Database(path)
    try:
        with database.connect() as db:
            names = [r["name"] for r in db.execute("SELECT name FROM experiments")]
            assert names == ["old"]
            db.execute("SELECT notes FROM runs").fetchall()  # the new column exists
    finally:
        database.close()
    assert _schema_version(path) == len(MIGRATIONS)


def test_database_from_a_newer_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "future.db"
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {len(MIGRATIONS) + 1}")
    conn.commit()
    conn.close()
    with pytest.raises(RuntimeError, match="newer mlops-lab"):
        Database(path)
