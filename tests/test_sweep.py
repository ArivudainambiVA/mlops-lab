from __future__ import annotations

from typing import Any

import pytest

from mlops_lab.errors import InvalidInputError
from mlops_lab.sweep import sample
from mlops_lab.workspace import Workspace


def _loss(lr: float, depth: int) -> dict[str, float]:
    return {"loss": (lr - 0.1) ** 2 + depth * 0.01}


def test_grid_search_tries_every_combination(lab: Any) -> None:
    result = lab.sweep(_loss, {"lr": [0.01, 0.1, 0.5], "depth": [1, 2]}, metric="loss")
    assert len(result.trials) == 6
    assert result.best_params == {"lr": 0.1, "depth": 1}
    assert result.best.value == pytest.approx(0.01)


def test_sweep_logs_a_parent_run_with_child_trials(lab: Any, workspace: Workspace) -> None:
    result = lab.sweep(_loss, {"lr": [0.1, 0.5], "depth": [1]}, name="tuning")
    (parent,) = [r for r in workspace.tracking.list_runs() if r.name == "tuning"]
    children = workspace.tracking.list_child_runs(parent.id)
    assert [c.name for c in children] == ["trial-0", "trial-1"]
    assert children[0].params == {"lr": "0.1", "depth": "1"}
    assert children[0].metrics["loss"] == pytest.approx(result.trials[0].value)
    assert parent.tags["sweep.best_trial"] == str(result.best.index)
    assert "sweep/best.json" in workspace.tracking.list_artifacts(parent.id)


def test_maximise_mode_picks_the_largest_value(lab: Any) -> None:
    result = lab.sweep(lambda x: x, {"x": [1, 2, 3]}, metric="score", mode="max")
    assert result.best_params == {"x": 3}


def test_random_sampling_is_reproducible_and_in_range() -> None:
    space = {"lr": (0.001, 1.0), "depth": (1, 5), "model": ["linear", "tree"]}
    first = sample(space, 5, seed=3)
    assert first == sample(space, 5, seed=3)
    for config in first:
        assert 0.001 <= config["lr"] <= 1.0
        assert 1 <= config["depth"] <= 5
        assert config["model"] in ("linear", "tree")


def test_grid_search_can_be_capped(lab: Any) -> None:
    result = lab.sweep(_loss, {"lr": [0.1, 0.2, 0.3], "depth": [1]}, n_trials=2)
    assert len(result.trials) == 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"method": "random"}, "n_trials"),
        ({"mode": "best"}, "mode must be"),
        ({"method": "bayes"}, "method must be"),
    ],
)
def test_bad_sweep_options_are_explained(lab: Any, kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(InvalidInputError, match=message):
        lab.sweep(_loss, {"lr": [0.1]}, **kwargs)


def test_grid_search_rejects_ranges(lab: Any) -> None:
    with pytest.raises(InvalidInputError, match="non-empty list"):
        lab.sweep(_loss, {"lr": (0.1, 1.0), "depth": [1]})


def test_train_must_report_the_metric(lab: Any) -> None:
    with pytest.raises(InvalidInputError, match="without 'loss'"):
        lab.sweep(lambda lr: {"acc": 1.0}, {"lr": [1]}, metric="loss")
