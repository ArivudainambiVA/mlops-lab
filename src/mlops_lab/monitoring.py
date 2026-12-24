"""Drift detection and prediction monitoring, in plain Python.

PSI (population stability index) compares how a feature's values are spread across bins in
two datasets. A common rule of thumb: below 0.1 is stable, 0.1 to 0.2 is a small shift, and
above 0.2 is a large shift that deserves a look.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from mlops_lab.datasets import dataset_rows, get_dataset
from mlops_lab.errors import InvalidInputError
from mlops_lab.workspace import Workspace

DEFAULT_THRESHOLD = 0.2


@dataclass(frozen=True)
class FeatureDrift:
    column: str
    psi: float
    ks: float
    drifted: bool
    reference_mean: float
    current_mean: float


def psi(expected: Sequence[float], actual: Sequence[float], bins: int = 10) -> float:
    """Population stability index. Bins are quantiles of ``expected``."""
    if not expected or not actual:
        raise InvalidInputError("PSI needs values in both samples.")
    ordered = sorted(expected)
    cuts = sorted({ordered[len(ordered) * i // bins] for i in range(1, bins)})

    def shares(values: Sequence[float]) -> list[float]:
        counts = [0] * (len(cuts) + 1)
        for value in values:
            counts[bisect.bisect_right(cuts, value)] += 1
        return [max(count / len(values), 1e-6) for count in counts]

    before, after = shares(expected), shares(actual)
    return sum((a - e) * math.log(a / e) for e, a in zip(before, after, strict=True))


def ks_statistic(a: Sequence[float], b: Sequence[float]) -> float:
    """Kolmogorov-Smirnov distance: the largest gap between the two cumulative curves."""
    if not a or not b:
        raise InvalidInputError("KS needs values in both samples.")
    sa, sb = sorted(a), sorted(b)
    gap = 0.0
    for point in sorted(set(sa) | set(sb)):
        gap = max(
            gap,
            abs(
                bisect.bisect_right(sa, point) / len(sa) - bisect.bisect_right(sb, point) / len(sb)
            ),
        )
    return gap


def _numbers(rows: Sequence[dict[str, str]], column: str) -> list[float]:
    """The column's values. Empty and ``nan`` cells are missing, so they are left out."""
    cells = [(row.get(column) or "").strip() for row in rows]
    values = [float(cell) for cell in cells if cell]
    return [value for value in values if not math.isnan(value)]


def _is_numeric(rows: Sequence[dict[str, str]], column: str) -> bool:
    try:
        return bool(_numbers(rows, column))
    except ValueError:
        return False


def drift_report(
    workspace: Workspace,
    reference: str,
    current: str,
    threshold: float = DEFAULT_THRESHOLD,
    columns: Sequence[str] | None = None,
) -> list[FeatureDrift]:
    """Compare the numeric columns of two logged datasets. Columns default to every numeric
    column of the reference dataset that also exists in the current one."""
    ref_rows = dataset_rows(workspace, reference)
    cur_rows = dataset_rows(workspace, current)
    if columns is None:
        shared = set(get_dataset(workspace, current).columns)
        columns = [
            c
            for c in get_dataset(workspace, reference).columns
            if c in shared and _is_numeric(ref_rows, c)
        ]
    report = []
    for column in columns:
        for name, rows in ((reference, ref_rows), (current, cur_rows)):
            if not _is_numeric(rows, column):  # skipping it would hide a real change
                raise InvalidInputError(
                    f"Column {column!r} of dataset {name!r} must hold numbers to check for drift."
                )
        expected = _numbers(ref_rows, column)
        actual = _numbers(cur_rows, column)
        score = psi(expected, actual)
        report.append(
            FeatureDrift(
                column,
                round(score, 4),
                round(ks_statistic(expected, actual), 4),
                score >= threshold,
                sum(expected) / len(expected),
                sum(actual) / len(actual),
            )
        )
    return report


def has_drift(report: Sequence[FeatureDrift]) -> bool:
    return any(item.drifted for item in report)


def prediction_summary(
    workspace: Workspace, model_name: str, version: int | None = None, limit: int = 20
) -> dict[str, Any]:
    """Counts, average latency and the latest predictions for a served model."""
    where = "WHERE model_name = ?"
    args: list[Any] = [model_name]
    if version is not None:
        where += " AND version = ?"
        args.append(version)
    with workspace.db.connect() as conn:
        stats = conn.execute(
            f"SELECT COUNT(*) AS count, AVG(latency_ms) AS avg_latency FROM predictions {where}",
            args,
        ).fetchone()
        recent = conn.execute(
            f"SELECT version, inputs, outputs, latency_ms, created_at FROM predictions {where}"
            " ORDER BY id DESC LIMIT ?",
            [*args, limit],
        ).fetchall()
    return {
        "count": int(stats["count"]),
        "avg_latency_ms": round(stats["avg_latency"] or 0.0, 3),
        "recent": [dict(r) for r in recent],
    }


def served_models(workspace: Workspace) -> list[dict[str, Any]]:
    """Every model version that has answered at least one request, busiest first."""
    with workspace.db.connect() as conn:
        rows = conn.execute(
            "SELECT model_name, version, COUNT(*) AS count, AVG(latency_ms) AS avg_latency,"
            " MAX(created_at) AS last_call FROM predictions"
            " GROUP BY model_name, version ORDER BY count DESC, model_name"
        ).fetchall()
    return [{**dict(r), "avg_latency": round(r["avg_latency"] or 0.0, 3)} for r in rows]
