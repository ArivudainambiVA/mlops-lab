from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from doubler import Estimator

from mlops_lab import signature
from mlops_lab.workspace import Workspace


@pytest.fixture(autouse=True)
def _autolog_off(lab: Any) -> Iterator[None]:
    yield
    lab.autolog(False)


def test_describe_covers_records_rows_and_scalars() -> None:
    assert signature.describe({"age": 25, "plan": "basic"}) == {
        "type": "record",
        "fields": {"age": "int", "plan": "text"},
    }
    assert signature.describe([[1.0, 2.0]]) == {
        "type": "rows",
        "columns": 2,
        "dtypes": ["float", "float"],
    }
    assert signature.describe([{"a": True}]) == {"type": "records", "fields": {"a": "bool"}}
    assert signature.describe(3.5) == {"type": "scalar", "dtype": "float"}


def test_the_input_signature_is_saved_with_the_model(lab: Any, workspace: Workspace) -> None:
    with lab.start_run() as run:
        lab.log_model({"weights": [1]}, input_example={"age": 25, "plan": "basic"})
    flavor = json.loads(workspace.tracking.artifact_path(run.id, "model/MLmodel.json").read_text())
    assert flavor["flavor"] == "pickle"
    assert flavor["signature"]["inputs"]["fields"] == {"age": "int", "plan": "text"}
    assert flavor["predict"] is False


def test_autolog_records_the_estimator_parameters_and_class(lab: Any, workspace: Workspace) -> None:
    lab.autolog()
    with lab.start_run(name="tuned") as run:
        lab.log_params({"alpha": 0.9})  # already set by the user: autolog must not clash with it
        lab.log_model(Estimator())
    stored = workspace.tracking.get_run(run.id)
    assert stored is not None
    assert stored.params == {"alpha": "0.9", "fit_intercept": "True"}  # None values are skipped
    assert stored.tags["model.class"] == "Estimator"


def test_autolog_is_off_by_default(lab: Any, workspace: Workspace) -> None:
    with lab.start_run() as run:
        lab.log_model(Estimator())
    stored = workspace.tracking.get_run(run.id)
    assert stored is not None
    assert stored.params == {}


def test_nested_runs_record_their_parent(lab: Any, workspace: Workspace) -> None:
    with lab.start_run(name="outer") as outer, lab.start_run(name="inner", nested=True) as inner:
        pass
    child = workspace.tracking.get_run(inner.id)
    assert child is not None
    assert child.parent_run_id == outer.id
    assert workspace.tracking.get_run(outer.id).parent_run_id is None  # type: ignore[union-attr]
