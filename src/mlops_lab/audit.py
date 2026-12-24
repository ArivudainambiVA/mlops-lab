"""An audit trail of changes made in the workspace: who did what, when. There is one local
user, so the trail records actions only; it does not check permissions."""

from __future__ import annotations

import sqlite3
from typing import Any

from mlops_lab.db import Database, utc_now


def record(conn: sqlite3.Connection, action: str, target: str, detail: str = "") -> None:
    """Add an entry. Call it inside the same ``Database.connect()`` block as the change."""
    conn.execute(
        "INSERT INTO audit_log (action, target, detail, created_at) VALUES (?, ?, ?, ?)",
        (action, target, detail, utc_now()),
    )


def list_entries(db: Database, limit: int = 100) -> list[dict[str, Any]]:
    """Newest first."""
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT id, action, target, detail, created_at FROM audit_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
