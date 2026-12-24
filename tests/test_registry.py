from __future__ import annotations

from typing import Any

import pytest

from mlops_lab.workspace import Workspace


def _logged_run(workspace: Workspace, model: object = "weights") -> str:
    tracking = workspace.tracking
    run = tracking.create_run(tracking.get_or_create_experiment("e").id)
    tracking.log_model(run.id, model)
    return run.id


def test_versions_increment_per_model(workspace: Workspace) -> None:
    run_id = _logged_run(workspace)
    source = f"runs:/{run_id}/model"
    first = workspace.registry.register("churn", source)
    second = workspace.registry.register("churn", source)
    other = workspace.registry.register("fraud", source)
    assert (first.version, second.version, other.version) == (1, 2, 1)

    model = workspace.registry.get_model("churn")
    assert model is not None
    assert [v.version for v in model.versions] == [2, 1]
    assert model.latest is not None
    assert model.latest.version == 2


def test_registering_a_missing_model_fails(workspace: Workspace) -> None:
    run_id = _logged_run(workspace)
    with pytest.raises(LookupError):
        workspace.registry.register("churn", f"runs:/{run_id}/nothing")
    assert workspace.registry.list_models() == []


@pytest.mark.parametrize("source", ["model", "runs:/abc/model", "runs:/" + "a" * 32 + "/../x"])
def test_malformed_sources_are_rejected(workspace: Workspace, source: str) -> None:
    with pytest.raises(ValueError):
        workspace.registry.register("churn", source)


@pytest.mark.parametrize("name", ["", "has space", "a/b", "x" * 65])
def test_invalid_model_names_are_rejected(workspace: Workspace, name: str) -> None:
    run_id = _logged_run(workspace)
    with pytest.raises(ValueError):
        workspace.registry.register(name, f"runs:/{run_id}/model")


def test_alias_moves_between_versions(workspace: Workspace) -> None:
    run_id = _logged_run(workspace)
    for _ in range(2):
        workspace.registry.register("churn", f"runs:/{run_id}/model")

    workspace.registry.set_alias("churn", "production", 1)
    workspace.registry.set_alias("churn", "production", 2)
    workspace.registry.set_alias("churn", "staging", 2)

    model = workspace.registry.get_model("churn")
    assert model is not None
    by_version = {v.version: v.aliases for v in model.versions}
    assert by_version == {1: (), 2: ("production", "staging")}

    workspace.registry.delete_alias("churn", "staging")
    refreshed = workspace.registry.get_model("churn")
    assert refreshed is not None
    assert refreshed.versions[0].aliases == ("production",)


def test_alias_needs_an_existing_version(workspace: Workspace) -> None:
    run_id = _logged_run(workspace)
    workspace.registry.register("churn", f"runs:/{run_id}/model")
    with pytest.raises(LookupError):
        workspace.registry.set_alias("churn", "production", 9)


def test_resolve_by_version_alias_and_run(workspace: Workspace) -> None:
    run_id = _logged_run(workspace)
    workspace.registry.register("churn", f"runs:/{run_id}/model")
    workspace.registry.set_alias("churn", "production", 1)

    expected = workspace.tracking.artifact_path(run_id, "model/model.pkl")
    registry = workspace.registry
    assert registry.resolve_model_file("models:/churn/1") == expected
    assert registry.resolve_model_file("models:/churn@production") == expected
    assert registry.resolve_model_file(f"runs:/{run_id}/model") == expected


@pytest.mark.parametrize("uri", ["models:/nope/1", "models:/churn/7", "models:/churn@missing"])
def test_unknown_model_uris_raise(workspace: Workspace, uri: str) -> None:
    run_id = _logged_run(workspace)
    workspace.registry.register("churn", f"runs:/{run_id}/model")
    with pytest.raises(LookupError):
        workspace.registry.resolve_model_file(uri)


def test_a_model_name_with_a_space_can_be_registered(lab: Any) -> None:
    with lab.start_run():
        uri = lab.log_model({"w": 1}, "my model")
    lab.register_model(uri, "spaced")
    assert lab.load_model("models:/spaced/1") == {"w": 1}
