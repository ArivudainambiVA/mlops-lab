from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from mlops_lab import pipelines
from mlops_lab.errors import InvalidInputError
from mlops_lab.workspace import Workspace

CALLS: list[str] = []


@pytest.fixture(autouse=True)
def _reset_calls() -> Iterator[None]:
    CALLS.clear()
    yield


def _make_pipeline(lab: Any) -> Any:
    @lab.step
    def prepare(path: str) -> list[int]:
        CALLS.append("prepare")
        return [1, 2, 3]

    @lab.step
    def train(data: list[int], lr: float) -> dict[str, float]:
        CALLS.append("train")
        return {"total": sum(data) * lr}

    @lab.pipeline(name="train-model")
    def train_pipeline(path: str = "x.csv", lr: float = 0.1) -> dict[str, float]:
        return train(prepare(path), lr)

    return train_pipeline


def _runs_named(workspace: Workspace, name: str) -> list[Any]:
    return [r for r in workspace.tracking.list_runs() if r.name == name and r.parent_run_id is None]


def test_steps_run_in_order_and_form_a_graph(lab: Any, workspace: Workspace) -> None:
    pipeline = _make_pipeline(lab)
    assert pipeline.run(lr=0.5) == {"total": 3.0}
    (parent,) = _runs_named(workspace, "train-model")
    assert parent.status == "FINISHED"
    assert parent.params == {"path": "x.csv", "lr": "0.5"}
    assert json.loads(parent.tags["pipeline.dag"]) == {"prepare": [], "train": ["prepare"]}

    steps = workspace.tracking.list_child_runs(parent.id)
    assert [s.name for s in steps] == ["prepare", "train"]
    assert steps[1].tags["depends_on"] == "prepare"
    assert CALLS == ["prepare", "train"]


def test_unchanged_steps_are_served_from_the_cache(lab: Any, workspace: Workspace) -> None:
    pipeline = _make_pipeline(lab)
    pipeline.run(lr=0.5)
    CALLS.clear()
    pipeline.run(lr=0.5)
    assert CALLS == []
    parent = _runs_named(workspace, "train-model")[0]  # newest first
    assert all(
        s.tags["step.cached"] == "true" for s in workspace.tracking.list_child_runs(parent.id)
    )


def test_changing_one_argument_reruns_only_the_affected_step(lab: Any) -> None:
    pipeline = _make_pipeline(lab)
    pipeline.run(lr=0.5)
    CALLS.clear()
    assert pipeline.run(lr=0.7) == pytest.approx({"total": 4.2})
    assert CALLS == ["train"]


def test_a_failing_step_fails_the_pipeline(lab: Any, workspace: Workspace) -> None:
    @lab.step
    def boom(value: int) -> int:
        raise ValueError("bad data")

    @lab.pipeline(name="broken")
    def broken() -> int:
        return boom(1)

    with pytest.raises(ValueError, match="bad data"):
        broken.run()
    (parent,) = _runs_named(workspace, "broken")
    assert parent.status == "FAILED"
    (step_run,) = workspace.tracking.list_child_runs(parent.id)
    assert step_run.status == "FAILED"


def test_retries_recover_from_transient_errors(lab: Any, workspace: Workspace) -> None:
    attempts = {"count": 0}

    @lab.step(retries=2, cache=False)
    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("try again")
        return "ok"

    @lab.pipeline(name="retry")
    def retry_pipeline() -> str:
        return flaky()

    assert retry_pipeline.run() == "ok"
    assert attempts["count"] == 3
    (parent,) = _runs_named(workspace, "retry")
    (step_run,) = workspace.tracking.list_child_runs(parent.id)
    assert step_run.tags["step.attempts"] == "3"


def test_steps_are_plain_functions_outside_a_pipeline(lab: Any, workspace: Workspace) -> None:
    pipeline = _make_pipeline(lab)
    before = workspace.tracking.count_runs()
    assert pipeline.func  # the decorated function is still reachable
    assert workspace.tracking.count_runs() == before


def test_clear_cache_forces_recomputation(lab: Any) -> None:
    pipeline = _make_pipeline(lab)
    pipeline.run(lr=0.5)
    assert lab.get_workspace().home.joinpath("cache").is_dir()
    assert pipelines.clear_cache() >= 2
    CALLS.clear()
    pipeline.run(lr=0.5)
    assert CALLS == ["prepare", "train"]


def test_run_pipeline_needs_a_pipeline() -> None:
    with pytest.raises(InvalidInputError, match="@pipeline"):
        pipelines.run_pipeline(lambda: 1)  # type: ignore[arg-type]


def test_a_damaged_cache_file_runs_the_step_again(lab: Any, workspace: Workspace) -> None:
    calls: list[int] = []

    @lab.step
    def load(x: int) -> list[int]:
        calls.append(x)
        return [x]

    @lab.pipeline
    def flow() -> list[int]:
        return load(1)

    flow.run()
    for file in (workspace.home / "cache").glob("*.pkl"):
        file.write_bytes(b"junk")
    assert flow.run() == [1]
    assert calls == [1, 1]
