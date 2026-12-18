"""Promotion gate: move an alias to a new model version only if it is measurably better."""

from __future__ import annotations

from dataclasses import dataclass

from mlops_lab.errors import InvalidInputError, NotFoundError
from mlops_lab.workspace import Workspace


@dataclass(frozen=True)
class PromotionResult:
    promoted: bool
    reason: str
    candidate_value: float | None
    current_version: int | None
    current_value: float | None


def promote(
    workspace: Workspace,
    name: str,
    version: int,
    alias: str = "production",
    metric: str = "accuracy",
    higher_is_better: bool = True,
) -> PromotionResult:
    """Point ``alias`` at ``version`` if its run's ``metric`` beats the current holder's."""
    model = workspace.registry.get_model(name)
    if model is None:
        raise NotFoundError(f"No registered model named {name!r}.")
    candidate = next((v for v in model.versions if v.version == version), None)
    if candidate is None:
        raise NotFoundError(f"Model {name!r} has no version {version}.")
    value = _metric(workspace, candidate.run_id, metric)
    if value is None:
        raise InvalidInputError(
            f"Version {version} has no {metric!r} metric; log it on its run before promoting."
        )
    current = next((v for v in model.versions if alias in v.aliases), None)
    if current is None:
        workspace.registry.set_alias(name, alias, version)
        return PromotionResult(True, f"No version had {alias!r} yet.", value, None, None)
    if current.version == version:
        return PromotionResult(
            False, f"Version {version} already has {alias!r}.", value, version, value
        )
    current_value = _metric(workspace, current.run_id, metric)
    if current_value is None:
        reason, better = f"Version {current.version} has no {metric!r} metric.", True
    else:
        better = value > current_value if higher_is_better else value < current_value
        reason = f"{metric} {value:g} vs {current_value:g} from version {current.version}: " + (
            "better, promoted." if better else "not better, kept."
        )
    if better:
        workspace.registry.set_alias(name, alias, version)
    return PromotionResult(better, reason, value, current.version, current_value)


def _metric(workspace: Workspace, run_id: str, metric: str) -> float | None:
    run = workspace.tracking.get_run(run_id)
    return None if run is None else run.metrics.get(metric)
