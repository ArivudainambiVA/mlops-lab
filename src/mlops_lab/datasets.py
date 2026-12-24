"""Dataset registry: a CSV file is copied into the workspace, fingerprinted and listed.

Fingerprints (SHA-256) let you prove which data a run used, and validation rules catch bad
rows before training. CSV only, to keep the package free of heavy dependencies.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlops_lab import audit
from mlops_lab.db import utc_now
from mlops_lab.errors import InvalidInputError, NotFoundError
from mlops_lab.workspace import DATASETS_DIR, Workspace

_NAME = re.compile(r"^[\w.-]{1,64}$")


@dataclass(frozen=True)
class Dataset:
    name: str
    sha256: str
    row_count: int
    columns: list[str]
    source: str
    created_at: str


@dataclass(frozen=True)
class ValidationReport:
    dataset: str
    rows: int
    issues: list[str]

    @property
    def ok(self) -> bool:
        return not self.issues


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    # "utf-8-sig" also accepts the byte order mark that Excel puts at the start of a file.
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        try:
            if not reader.fieldnames:
                raise InvalidInputError(f"{path.name} has no header row.")
            return list(reader.fieldnames), list(reader)
        except UnicodeDecodeError as exc:
            raise InvalidInputError(f"{path.name} is not UTF-8 text; save it as UTF-8.") from exc
        except csv.Error as exc:
            raise InvalidInputError(f"{path.name} is not a readable CSV file: {exc}") from exc


def log_dataset(
    workspace: Workspace, path: str | Path, name: str | None = None, run_id: str | None = None
) -> Dataset:
    """Copy a CSV into the workspace and record its fingerprint. Logging the same name again
    replaces the copy, so keep names unique per dataset version."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"No such file: {source}")
    name = name or source.stem
    if not _NAME.match(name):
        raise InvalidInputError("Dataset name must be 1-64 letters, digits, '.', '_' or '-'.")
    columns, rows = read_csv(source)
    digest = fingerprint(source)
    target = workspace.home / DATASETS_DIR / f"{name}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    with workspace.db.connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO datasets (name, sha256, row_count, columns, source, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (name, digest, len(rows), json.dumps(columns), str(source), utc_now()),
        )
        if run_id is not None:
            conn.execute(
                "INSERT OR REPLACE INTO run_inputs (run_id, dataset, sha256) VALUES (?, ?, ?)",
                (run_id, name, digest),
            )
        audit.record(conn, "log_dataset", name, f"{len(rows)} rows, sha256 {digest[:12]}")
    return get_dataset(workspace, name)


def get_dataset(workspace: Workspace, name: str) -> Dataset:
    with workspace.db.connect() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise NotFoundError(f"No dataset named {name!r}.")
    return _to_dataset(row)


def list_datasets(workspace: Workspace) -> list[Dataset]:
    with workspace.db.connect() as conn:
        rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC, name").fetchall()
    return [_to_dataset(r) for r in rows]


def dataset_rows(workspace: Workspace, name: str) -> list[dict[str, str]]:
    get_dataset(workspace, name)  # raises if unknown
    _, rows = read_csv(workspace.home / DATASETS_DIR / f"{name}.csv")
    return rows


def validate_rows(
    columns: Sequence[str],
    rows: Sequence[Mapping[str, str]],
    rules: Mapping[str, Mapping[str, Any]],
    label: str = "data",
) -> ValidationReport:
    """Check rows against per-column rules. Supported rule keys:

    ``required`` (default True: empty cells are issues), ``type`` (``number``, ``int`` or
    ``text``), ``min`` and ``max`` (numbers), ``allowed`` (a list of values).
    """
    issues: list[str] = []
    for column in rules:
        if column not in columns:
            issues.append(f"missing column {column!r}")
    for index, row in enumerate(rows, start=1):
        for column, rule in rules.items():
            if column not in columns:
                continue
            value = (row.get(column) or "").strip()
            if value == "":
                if rule.get("required", True):
                    issues.append(f"row {index}: {column} is empty")
                continue
            issues.extend(_check_value(index, column, value, rule))
    return ValidationReport(label, len(rows), issues)


def validate_dataset(
    workspace: Workspace, name: str, rules: Mapping[str, Mapping[str, Any]]
) -> ValidationReport:
    dataset = get_dataset(workspace, name)
    rows = dataset_rows(workspace, name)
    return validate_rows(dataset.columns, rows, rules, label=name)


def _check_value(index: int, column: str, value: str, rule: Mapping[str, Any]) -> list[str]:
    kind = rule.get("type", "text")
    issues: list[str] = []
    number: float | None = None
    if kind in ("number", "int"):
        try:
            number = float(value)
        except ValueError:
            return [f"row {index}: {column}={value!r} is not a number"]
        if kind == "int" and not number.is_integer():
            issues.append(f"row {index}: {column}={value!r} is not a whole number")
    if number is not None:
        if "min" in rule and number < rule["min"]:
            issues.append(f"row {index}: {column}={value} is below {rule['min']}")
        if "max" in rule and number > rule["max"]:
            issues.append(f"row {index}: {column}={value} is above {rule['max']}")
    if "allowed" in rule and value not in [str(a) for a in rule["allowed"]]:
        issues.append(f"row {index}: {column}={value!r} is not one of {rule['allowed']}")
    return issues


def _to_dataset(row: Any) -> Dataset:
    return Dataset(
        name=row["name"],
        sha256=row["sha256"],
        row_count=row["row_count"],
        columns=json.loads(row["columns"]),
        source=row["source"],
        created_at=row["created_at"],
    )


def parse_rules(text: str) -> dict[str, dict[str, Any]]:
    """Read rules written one per line, e.g. ``age number 0 120`` (column, type, min, max).

    The type is ``number``, ``int`` or ``text``. Min and max are optional.
    """
    rules: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if not 2 <= len(parts) <= 4 or parts[1] not in ("number", "int", "text"):
            raise InvalidInputError(f"Rule on line {number} should be: column type [min] [max]")
        rule: dict[str, Any] = {"type": parts[1]}
        try:
            if len(parts) >= 3:
                rule["min"] = float(parts[2])
            if len(parts) == 4:
                rule["max"] = float(parts[3])
        except ValueError as exc:
            raise InvalidInputError(f"Min and max on line {number} must be numbers.") from exc
        rules[parts[0]] = rule
    return rules
