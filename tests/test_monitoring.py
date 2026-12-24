from __future__ import annotations

from pathlib import Path

import pytest

from mlops_lab import datasets, monitoring, serving
from mlops_lab.errors import InvalidInputError
from mlops_lab.workspace import Workspace


def test_psi_is_zero_for_the_same_sample() -> None:
    values = [i / 100 for i in range(100)]
    assert monitoring.psi(values, values) == pytest.approx(0, abs=1e-6)


def test_psi_grows_when_the_sample_shifts() -> None:
    values = [i / 100 for i in range(100)]
    shifted = [v + 0.5 for v in values]
    assert monitoring.psi(values, shifted) > 0.2


def test_ks_distance_bounds() -> None:
    assert monitoring.ks_statistic([1, 2, 3], [1, 2, 3]) == 0
    assert monitoring.ks_statistic([0, 0, 0], [10, 10, 10]) == 1


def _write(path: Path, ages: list[int], incomes: list[int]) -> Path:
    lines = ["age,income"] + [f"{a},{i}" for a, i in zip(ages, incomes, strict=True)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_drift_report_flags_only_the_shifted_column(workspace: Workspace, tmp_path: Path) -> None:
    ages = [20 + (i % 40) for i in range(200)]
    incomes = [30000 + (i * 37) % 5000 for i in range(200)]
    datasets.log_dataset(workspace, _write(tmp_path / "train.csv", ages, incomes), "train")
    datasets.log_dataset(
        workspace, _write(tmp_path / "march.csv", [a + 30 for a in ages], incomes), "march"
    )
    report = {item.column: item for item in monitoring.drift_report(workspace, "train", "march")}
    assert report["age"].drifted
    assert not report["income"].drifted
    assert monitoring.has_drift(list(report.values()))


def test_prediction_summary_counts_and_lists_recent_calls(workspace: Workspace) -> None:
    uri = "runs:/" + "a" * 32 + "/model"
    serving.record_prediction(workspace, uri, [[1]], [2], 1.5)
    serving.record_prediction(workspace, uri, [[2]], [4], 2.5)
    summary = monitoring.prediction_summary(workspace, uri)
    assert summary["count"] == 2
    assert summary["avg_latency_ms"] == 2.0
    assert len(summary["recent"]) == 2


def _log(workspace: Workspace, folder: Path, name: str, text: str) -> None:
    path = folder / f"{name}.csv"
    path.write_text(text, encoding="utf-8")
    datasets.log_dataset(workspace, path)


@pytest.mark.parametrize("cell", ["unknown", ""])
def test_a_column_that_stopped_being_numeric_is_named(
    workspace: Workspace, tmp_path: Path, cell: str
) -> None:
    _log(workspace, tmp_path, "train", "id,age\n1,30\n2,40\n")
    _log(workspace, tmp_path, "march", f"id,age\n1,{cell}\n2,{cell}\n")
    with pytest.raises(InvalidInputError, match="'age' of dataset 'march'"):
        monitoring.drift_report(workspace, "train", "march")


def test_drift_copes_with_extra_cells_and_nan(workspace: Workspace, tmp_path: Path) -> None:
    _log(workspace, tmp_path, "messy", "age,plan\n30,a,extra\nnan,b\n40,c\n")
    (item,) = monitoring.drift_report(workspace, "messy", "messy")
    assert (item.column, item.psi, item.ks) == ("age", 0, 0)
