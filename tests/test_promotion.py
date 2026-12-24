from __future__ import annotations

from typing import Any

import pytest

from mlops_lab.errors import InvalidInputError
from mlops_lab.workspace import Workspace


def _version(lab: Any, score: float, metric: str = "accuracy", name: str = "churn") -> int:
    with lab.start_run(name=f"score-{score}"):
        lab.log_metric(metric, score)
        uri = lab.log_model({"score": score})
    return int(lab.register_model(uri, name).version)


def _production(workspace: Workspace) -> int:
    return workspace.registry.resolve_version("models:/churn@production").version  # type: ignore[union-attr]


def test_first_version_gets_the_alias(lab: Any, workspace: Workspace) -> None:
    result = lab.promote("churn", _version(lab, 0.8))
    assert result.promoted
    assert "No version had" in result.reason
    assert _production(workspace) == 1


def test_a_better_candidate_takes_the_alias(lab: Any, workspace: Workspace) -> None:
    lab.promote("churn", _version(lab, 0.8))
    result = lab.promote("churn", _version(lab, 0.9))
    assert result.promoted and result.current_version == 1
    assert _production(workspace) == 2


def test_a_worse_candidate_is_kept_out(lab: Any, workspace: Workspace) -> None:
    lab.promote("churn", _version(lab, 0.9))
    result = lab.promote("churn", _version(lab, 0.8))
    assert not result.promoted
    assert "not better" in result.reason
    assert _production(workspace) == 1


def test_lower_is_better_for_losses(lab: Any, workspace: Workspace) -> None:
    lab.promote("churn", _version(lab, 0.3, metric="loss"), metric="loss", higher_is_better=False)
    result = lab.promote(
        "churn", _version(lab, 0.1, metric="loss"), metric="loss", higher_is_better=False
    )
    assert result.promoted


def test_promoting_the_current_version_changes_nothing(lab: Any) -> None:
    version = _version(lab, 0.9)
    lab.promote("churn", version)
    result = lab.promote("churn", version)
    assert not result.promoted
    assert "already" in result.reason


def test_a_version_without_the_metric_cannot_be_promoted(lab: Any) -> None:
    version = _version(lab, 0.9, metric="other")
    with pytest.raises(InvalidInputError, match="no 'accuracy' metric"):
        lab.promote("churn", version)
