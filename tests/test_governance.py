from __future__ import annotations

from typing import Any

import pytest

from mlops_lab import audit
from mlops_lab.errors import InvalidInputError, NotFoundError
from mlops_lab.workspace import Workspace


def _actions(workspace: Workspace) -> list[str]:
    return [entry["action"] for entry in audit.list_entries(workspace.db)]


def test_registry_changes_are_audited(lab: Any, workspace: Workspace) -> None:
    with lab.start_run():
        uri = lab.log_model({"a": 1})
    version = lab.register_model(uri, "churn")
    lab.set_alias("churn", "production", version.version)
    workspace.registry.delete_alias("churn", "production")
    assert {"register_model", "set_alias", "delete_alias"} <= set(_actions(workspace))


def test_a_run_behind_a_model_version_cannot_be_deleted(lab: Any, workspace: Workspace) -> None:
    with lab.start_run() as run:
        uri = lab.log_model({"a": 1})
    lab.register_model(uri, "churn")
    with pytest.raises(InvalidInputError, match="remove it from the registry first"):
        lab.delete_run(run.id)
    assert workspace.tracking.get_run(run.id) is not None


def test_deleting_a_sweep_removes_its_trials(lab: Any, workspace: Workspace) -> None:
    result = lab.sweep(lambda lr: {"loss": lr}, {"lr": [0.1, 0.2]}, name="gone")
    (parent,) = [r for r in workspace.tracking.list_runs() if r.name == "gone"]
    trial_ids = [t.run_id for t in result.trials]
    lab.delete_run(parent.id)
    assert workspace.tracking.get_run(parent.id) is None
    assert all(workspace.tracking.get_run(i) is None for i in trial_ids)
    assert not (workspace.tracking.artifact_root / parent.id).exists()
    assert "delete_run" in _actions(workspace)


def test_deleting_an_unknown_run_is_not_found(lab: Any) -> None:
    with pytest.raises(NotFoundError):
        lab.delete_run("0" * 32)


def test_experiments_can_be_renamed_but_not_onto_each_other(lab: Any, workspace: Workspace) -> None:
    first = workspace.tracking.get_or_create_experiment("alpha")
    workspace.tracking.get_or_create_experiment("beta")
    with pytest.raises(InvalidInputError, match="already exists"):
        lab.rename_experiment(first.id, "beta")
    lab.rename_experiment(first.id, "gamma")
    assert workspace.tracking.get_experiment(first.id).name == "gamma"  # type: ignore[union-attr]
    assert "rename_experiment" in _actions(workspace)


def test_lineage_describes_where_a_version_came_from(lab: Any, workspace: Workspace) -> None:
    with lab.start_run(name="baseline") as run:
        lab.log_params({"lr": 0.1})
        lab.log_metric("accuracy", 0.9)
        uri = lab.log_model({"a": 1})
    version = lab.register_model(uri, "churn")
    lab.set_alias("churn", "production", version.version)
    lineage = workspace.registry.lineage("churn", version.version)
    assert lineage["run"]["id"] == run.id
    assert lineage["run"]["params"] == {"lr": "0.1"}
    assert lineage["run"]["metrics"] == {"accuracy": 0.9}
    assert lineage["aliases"] == ["production"]
    assert lineage["predictions_served"] == 0


def test_lineage_of_an_unknown_version_is_not_found(lab: Any, workspace: Workspace) -> None:
    with pytest.raises(NotFoundError):
        workspace.registry.lineage("churn", 1)
