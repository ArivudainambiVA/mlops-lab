from __future__ import annotations

from pathlib import Path

import pytest

from mlops_lab.models import FAILED, FINISHED, RUNNING
from mlops_lab.workspace import Workspace


def test_experiment_is_created_once(workspace: Workspace) -> None:
    first = workspace.tracking.get_or_create_experiment("churn")
    second = workspace.tracking.get_or_create_experiment("churn")
    assert first.id == second.id
    assert [e.name for e in workspace.tracking.list_experiments()] == ["churn"]


def test_blank_experiment_name_is_rejected(workspace: Workspace) -> None:
    with pytest.raises(ValueError):
        workspace.tracking.get_or_create_experiment("   ")


def test_run_lifecycle(workspace: Workspace) -> None:
    tracking = workspace.tracking
    experiment = tracking.get_or_create_experiment("e")
    run = tracking.create_run(experiment.id, "first")
    assert tracking.get_run(run.id).status == RUNNING  # type: ignore[union-attr]

    tracking.finish_run(run.id)
    finished = tracking.get_run(run.id)
    assert finished is not None
    assert finished.status == FINISHED
    assert finished.end_time is not None

    other = tracking.create_run(experiment.id)
    tracking.finish_run(other.id, failed=True)
    assert tracking.get_run(other.id).status == FAILED  # type: ignore[union-attr]


def test_runs_are_listed_newest_first_and_counted(workspace: Workspace) -> None:
    tracking = workspace.tracking
    experiment = tracking.get_or_create_experiment("e")
    ids = [tracking.create_run(experiment.id, f"r{i}").id for i in range(3)]
    assert [r.id for r in tracking.list_runs(experiment.id)] == ids[::-1]
    assert tracking.get_experiment(experiment.id).run_count == 3  # type: ignore[union-attr]
    assert tracking.count_runs() == 3


def test_params_are_write_once(workspace: Workspace) -> None:
    tracking = workspace.tracking
    run = tracking.create_run(tracking.get_or_create_experiment("e").id)
    tracking.log_param(run.id, "lr", 0.1)
    tracking.log_param(run.id, "lr", 0.1)  # same value is fine
    with pytest.raises(ValueError, match="cannot be changed"):
        tracking.log_param(run.id, "lr", 0.2)
    assert tracking.get_run(run.id).params == {"lr": "0.1"}  # type: ignore[union-attr]


def test_metric_history_and_latest_value(workspace: Workspace) -> None:
    tracking = workspace.tracking
    run = tracking.create_run(tracking.get_or_create_experiment("e").id)
    for step, value in enumerate([3.0, 2.0, 1.0]):
        tracking.log_metric(run.id, "loss", value, step)
    tracking.log_metric(run.id, "loss", 0.5, step=2)  # same step overwrites

    assert [p.value for p in tracking.metric_history(run.id, "loss")] == [3.0, 2.0, 0.5]
    assert tracking.get_run(run.id).metrics == {"loss": 0.5}  # type: ignore[union-attr]


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_metrics_are_rejected(workspace: Workspace, value: float) -> None:
    tracking = workspace.tracking
    run = tracking.create_run(tracking.get_or_create_experiment("e").id)
    with pytest.raises(ValueError, match="finite"):
        tracking.log_metric(run.id, "loss", value)


def test_artifacts_are_copied_and_listed(workspace: Workspace, tmp_path: Path) -> None:
    tracking = workspace.tracking
    run = tracking.create_run(tracking.get_or_create_experiment("e").id)
    source = tmp_path / "notes.txt"
    source.write_text("hello")

    assert tracking.log_artifact(run.id, source, "docs") == "docs/notes.txt"
    tracking.log_model(run.id, {"a": 1})
    assert tracking.list_artifacts(run.id) == ["docs/notes.txt", "model/model.pkl"]
    assert tracking.artifact_path(run.id, "docs/notes.txt").read_text() == "hello"


def test_missing_artifact_source_is_reported(workspace: Workspace, tmp_path: Path) -> None:
    tracking = workspace.tracking
    run = tracking.create_run(tracking.get_or_create_experiment("e").id)
    with pytest.raises(FileNotFoundError):
        tracking.log_artifact(run.id, tmp_path / "nope.txt")


@pytest.mark.parametrize("relative", ["../escape.txt", "a/../../escape.txt", "/etc/passwd"])
def test_artifact_paths_cannot_escape_the_run_folder(workspace: Workspace, relative: str) -> None:
    run = workspace.tracking.create_run(workspace.tracking.get_or_create_experiment("e").id)
    with pytest.raises(ValueError):
        workspace.tracking.artifact_path(run.id, relative)


def test_run_ids_cannot_be_paths(workspace: Workspace) -> None:
    with pytest.raises(ValueError):
        workspace.tracking.artifact_path("../other", "x")
