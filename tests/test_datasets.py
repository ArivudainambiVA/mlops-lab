from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from mlops_lab import datasets
from mlops_lab.workspace import Workspace

CSV = "age,income,plan\n25,50000,basic\n40,,premium\n-3,70000,basic\n"


def _csv(tmp_path: Path, text: str = CSV, name: str = "churn.csv") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_logging_fingerprints_and_describes_the_file(workspace: Workspace, tmp_path: Path) -> None:
    path = _csv(tmp_path)
    dataset = datasets.log_dataset(workspace, path)
    assert dataset.name == "churn"
    assert dataset.row_count == 3
    assert dataset.columns == ["age", "income", "plan"]
    assert dataset.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [d.name for d in datasets.list_datasets(workspace)] == ["churn"]
    assert datasets.dataset_rows(workspace, "churn")[0]["age"] == "25"


def test_logging_inside_a_run_links_the_dataset(
    lab: Any, workspace: Workspace, tmp_path: Path
) -> None:
    with lab.start_run() as run:
        lab.log_dataset(_csv(tmp_path))
    with workspace.db.connect() as conn:
        linked = conn.execute(
            "SELECT dataset FROM run_inputs WHERE run_id = ?", (run.id,)
        ).fetchall()
    assert [row["dataset"] for row in linked] == ["churn"]


def test_validation_reports_each_problem(workspace: Workspace, tmp_path: Path) -> None:
    datasets.log_dataset(workspace, _csv(tmp_path))
    report = datasets.validate_dataset(
        workspace,
        "churn",
        {
            "age": {"type": "int", "min": 0, "max": 120},
            "income": {"type": "number"},
            "plan": {"allowed": ["basic", "premium"]},
            "missing": {"type": "text"},
        },
    )
    assert not report.ok
    text = "\n".join(report.issues)
    assert "row 2: income is empty" in text
    assert "row 3: age=-3 is below 0" in text
    assert "missing column 'missing'" in text


def test_clean_data_passes(workspace: Workspace, tmp_path: Path) -> None:
    datasets.log_dataset(workspace, _csv(tmp_path, "age\n1\n2\n"))
    report = datasets.validate_dataset(workspace, "churn", {"age": {"type": "number", "min": 0}})
    assert report.ok
    assert report.rows == 2


def test_unknown_dataset_is_not_found(workspace: Workspace) -> None:
    from mlops_lab.errors import NotFoundError

    with pytest.raises(NotFoundError):
        datasets.get_dataset(workspace, "nope")


def test_excel_byte_order_mark_is_not_part_of_the_first_column(
    workspace: Workspace, tmp_path: Path
) -> None:
    path = tmp_path / "excel.csv"
    path.write_text("age\n1\n", encoding="utf-8-sig")
    assert datasets.log_dataset(workspace, path).columns == ["age"]
