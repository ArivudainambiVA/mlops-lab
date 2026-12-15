from __future__ import annotations

from typing import Any

import pytest

from mlops_lab.workspace import Workspace


def test_end_to_end_workflow(lab: Any, workspace: Workspace) -> None:
    lab.set_experiment("house-prices")
    with lab.start_run(name="baseline") as run:
        lab.log_params({"lr": 0.1, "epochs": 2})
        lab.log_metric("loss", 1.0, step=0)
        lab.log_metric("loss", 0.5, step=1)
        uri = lab.log_model({"weights": [1, 2, 3]})

    assert uri == f"runs:/{run.id}/model"
    version = lab.register_model(uri, "house-price")
    lab.set_alias("house-price", "production", version.version)

    assert lab.load_model("models:/house-price@production") == {"weights": [1, 2, 3]}
    stored = workspace.tracking.get_run(run.id)
    assert stored is not None
    assert stored.status == "FINISHED"
    assert stored.params == {"lr": "0.1", "epochs": "2"}
    assert stored.metrics == {"loss": 0.5}


def test_failed_run_is_marked_and_error_propagates(lab: Any, workspace: Workspace) -> None:
    with pytest.raises(ZeroDivisionError), lab.start_run() as run:
        1 / 0  # noqa: B018
    assert workspace.tracking.get_run(run.id).status == "FAILED"  # type: ignore[union-attr]


def test_logging_needs_an_active_run(lab: Any) -> None:
    with pytest.raises(RuntimeError, match="No active run"):
        lab.log_metric("loss", 1.0)


def test_nested_runs_are_not_supported(lab: Any) -> None:
    with lab.start_run(), pytest.raises(RuntimeError, match="still active"):
        lab.start_run()


def test_default_experiment_is_used_when_none_is_set(lab: Any, workspace: Workspace) -> None:
    with lab.start_run():
        pass
    assert [e.name for e in workspace.tracking.list_experiments()] == ["default"]
