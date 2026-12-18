from __future__ import annotations

import json
import platform
from typing import Any

import pytest

import mlops_lab
from mlops_lab.environment import installed_packages
from mlops_lab.errors import NotFoundError
from mlops_lab.workspace import Workspace


def test_run_tags_can_be_added_and_changed(workspace: Workspace) -> None:
    tracking = workspace.tracking
    run = tracking.create_run(tracking.get_or_create_experiment("e").id)
    tracking.set_tags(run.id, {"team": "data", "stage": "dev"})
    tracking.set_tags(run.id, {"stage": "prod"})
    stored = tracking.get_run(run.id)
    assert stored is not None
    assert stored.tags == {"team": "data", "stage": "prod"}


def test_experiment_tags(workspace: Workspace) -> None:
    tracking = workspace.tracking
    experiment = tracking.get_or_create_experiment("churn")
    tracking.set_experiment_tags(experiment.id, {"owner": "ml-team"})
    found = tracking.find_experiment("churn")
    assert found is not None
    assert found.tags == {"owner": "ml-team"}
    assert tracking.find_experiment("nope") is None


def test_notes_and_text_and_dict_artifacts(workspace: Workspace) -> None:
    tracking = workspace.tracking
    run = tracking.create_run(tracking.get_or_create_experiment("e").id)
    tracking.set_notes(run.id, "baseline with default settings")
    stored = tracking.get_run(run.id)
    assert stored is not None
    assert stored.notes == "baseline with default settings"

    tracking.log_text(run.id, "all good", "reports/status.txt")
    assert tracking.artifact_path(run.id, "reports/status.txt").read_text("utf-8") == "all good"

    tracking.log_dict(run.id, {"accuracy": 0.9, "labels": ["a", "b"]}, "reports/metrics.json")
    saved = json.loads(tracking.artifact_path(run.id, "reports/metrics.json").read_text("utf-8"))
    assert saved == {"accuracy": 0.9, "labels": ["a", "b"]}

    with pytest.raises(ValueError, match="must not be empty"):
        tracking.log_text(run.id, "x", "/")


def test_dict_values_json_cannot_hold_are_saved_as_text(workspace: Workspace) -> None:
    tracking = workspace.tracking
    run = tracking.create_run(tracking.get_or_create_experiment("e").id)
    tracking.log_dict(run.id, {"path": workspace.home}, "info.json")
    saved = json.loads(tracking.artifact_path(run.id, "info.json").read_text("utf-8"))
    assert saved == {"path": str(workspace.home)}


def test_store_search_by_experiment_and_filter(workspace: Workspace) -> None:
    tracking = workspace.tracking
    churn = tracking.get_or_create_experiment("churn")
    other = tracking.get_or_create_experiment("other")
    for experiment, loss in ((churn, 0.2), (churn, 0.8), (other, 0.1)):
        run = tracking.create_run(experiment.id, f"{experiment.name}-{loss}")
        tracking.log_metric(run.id, "loss", loss)

    found = tracking.search_runs("metrics.loss < 0.5", experiment="churn")
    assert [r.name for r in found] == ["churn-0.2"]
    assert len(tracking.search_runs(experiment=None)) == 3
    with pytest.raises(NotFoundError):
        tracking.search_runs(experiment="missing")


def test_sdk_tags_notes_and_search(lab: Any, workspace: Workspace) -> None:
    lab.set_experiment("churn")
    lab.set_experiment_tags({"owner": "ml-team"})
    with lab.start_run(name="a", tags={"team": "data"}) as first:
        lab.log_metric("loss", 0.3)
        lab.set_tag("stage", "dev")
        lab.set_notes("first try")
        lab.log_text("hello", "notes/hello.txt")
        lab.log_dict({"k": 1}, "out/data.json")
    with lab.start_run(name="b"):
        lab.log_metric("loss", 0.9)

    found = lab.search_runs("metrics.loss < 0.5 and tags.team = 'data'")
    assert [r.name for r in found] == ["a"]
    stored = workspace.tracking.get_run(first.id)
    assert stored is not None
    assert stored.tags == {"team": "data", "stage": "dev"}
    assert stored.notes == "first try"
    assert len(lab.search_runs(experiment="churn")) == 2
    with pytest.raises(NotFoundError):
        lab.search_runs(experiment="nope")


def test_sdk_tag_helpers_need_an_active_run(lab: Any) -> None:
    with pytest.raises(RuntimeError, match="No active run"):
        lab.set_tag("team", "data")
    with pytest.raises(RuntimeError, match="No experiment selected"):
        lab.set_experiment_tags({"owner": "x"})


def test_log_environment_records_the_machine_and_packages(lab: Any, workspace: Workspace) -> None:
    with lab.start_run() as run:
        lab.log_environment()
    stored = workspace.tracking.get_run(run.id)
    assert stored is not None
    assert stored.tags["env.python"] == platform.python_version()
    assert stored.tags["env.mlops_lab"] == mlops_lab.__version__
    assert "env.command" in stored.tags
    assert "environment/requirements.txt" in workspace.tracking.list_artifacts(run.id)
    text = workspace.tracking.artifact_path(run.id, "environment/requirements.txt").read_text(
        "utf-8"
    )
    assert any(line.lower().startswith("pytest==") for line in text.splitlines())


def test_installed_packages_are_sorted_pins() -> None:
    pins = installed_packages()
    assert pins == sorted(pins, key=str.lower)
    assert all("==" in pin for pin in pins)
