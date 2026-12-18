"""A local feature store: named feature groups keyed by entity, with event times.

``get_features(..., as_of=t)`` returns the values that were known at time ``t``. Training
data should always be built with ``point_in_time_join``, so it never sees the future.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from mlops_lab.errors import InvalidInputError
from mlops_lab.workspace import Workspace


def _timestamp(value: str | None) -> str:
    """ISO 8601 with microseconds and a UTC offset, so that text comparison matches time order."""
    if value is None:
        moment = datetime.now(timezone.utc)
    else:
        try:
            moment = datetime.fromisoformat(value)
        except ValueError as exc:
            raise InvalidInputError(f"Not an ISO 8601 time: {value!r}") from exc
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat(timespec="microseconds")


def write_features(
    workspace: Workspace,
    group: str,
    entity_key: str,
    values: Mapping[str, Any],
    event_time: str | None = None,
) -> str:
    """Store the feature values of one entity at ``event_time`` (default: now). Returns the time."""
    if not group or not entity_key:
        raise InvalidInputError("Feature group and entity key must not be empty.")
    stamp = _timestamp(event_time)
    with workspace.db.connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO feature_rows"
            " (feature_group, entity_key, event_time, values_json) VALUES (?, ?, ?, ?)",
            (group, str(entity_key), stamp, json.dumps(dict(values), default=str)),
        )
    return stamp


def get_features(
    workspace: Workspace, group: str, entity_key: str, as_of: str | None = None
) -> dict[str, Any] | None:
    """The latest values known for an entity at ``as_of`` (default: now), or None."""
    stamp = _timestamp(as_of)
    with workspace.db.connect() as conn:
        row = conn.execute(
            "SELECT values_json FROM feature_rows"
            " WHERE feature_group = ? AND entity_key = ? AND event_time <= ?"
            " ORDER BY event_time DESC LIMIT 1",
            (group, str(entity_key), stamp),
        ).fetchone()
    return None if row is None else json.loads(row["values_json"])


def point_in_time_join(
    workspace: Workspace, group: str, events: Sequence[tuple[str, str]]
) -> list[dict[str, Any] | None]:
    """For each ``(entity_key, event_time)``, the features known at that time (or None)."""
    return [get_features(workspace, group, entity, as_of=when) for entity, when in events]


def list_feature_groups(workspace: Workspace) -> list[dict[str, Any]]:
    with workspace.db.connect() as conn:
        rows = conn.execute(
            "SELECT feature_group, COUNT(*) AS rows, COUNT(DISTINCT entity_key) AS entities,"
            " MAX(event_time) AS latest FROM feature_rows GROUP BY feature_group"
            " ORDER BY feature_group"
        ).fetchall()
    return [dict(r) for r in rows]
