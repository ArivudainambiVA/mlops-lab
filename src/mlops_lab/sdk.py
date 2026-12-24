"""The Python API used from scripts and notebooks. It mirrors MLflow's vocabulary
(experiments, runs, params, metrics, artifacts, aliases) so skills carry over."""

from __future__ import annotations

import contextlib
import pickle
import traceback
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any

from mlops_lab import datasets, features, llm, promotion, signature
from mlops_lab.environment import REQUIREMENTS_FILE, environment_tags, installed_packages
from mlops_lab.models import ModelVersion, Run
from mlops_lab.tracking import ERROR_FILE
from mlops_lab.workspace import Workspace

_workspace: Workspace | None = None
_experiment_id: int | None = None
_runs: list[ActiveRun] = []
_autolog_enabled = False


def get_workspace() -> Workspace:
    """The workspace used by the functions below (created on first use)."""
    global _workspace
    if _workspace is None:
        _workspace = Workspace()
    return _workspace


def set_workspace(home: str | Path | None = None) -> Workspace:
    """Use a different workspace folder (``None`` means the default one)."""
    global _workspace
    close()
    _workspace = Workspace(home)
    return _workspace


def close() -> None:
    """End any active runs and release the workspace. It is reopened on next use."""
    global _workspace, _experiment_id
    while _runs:
        end_run()
    if _workspace is not None:
        _workspace.close()
    _workspace, _experiment_id = None, None


def set_experiment(name: str) -> None:
    """Choose the experiment new runs are filed under, creating it if needed."""
    global _experiment_id
    _experiment_id = get_workspace().tracking.get_or_create_experiment(name).id


def set_experiment_tags(tags: Mapping[str, Any]) -> None:
    """Add or change tags on the experiment chosen with ``set_experiment``."""
    if _experiment_id is None:
        raise RuntimeError("No experiment selected. Call set_experiment() first.")
    get_workspace().tracking.set_experiment_tags(_experiment_id, tags)


class ActiveRun:
    """A run in progress. Use it as a context manager so it is always closed."""

    def __init__(self, run_id: str, name: str) -> None:
        self.id = run_id
        self.name = name

    def __enter__(self) -> ActiveRun:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc is not None:
            _save_error(self.id, exc)
        end_run(failed=exc_type is not None)


def start_run(
    name: str | None = None,
    tags: Mapping[str, Any] | None = None,
    nested: bool = False,
) -> ActiveRun:
    """Start a run. Pass ``nested=True`` to start a child run inside the active one (used by
    sweeps and pipelines)."""
    if _runs and not nested:
        raise RuntimeError(
            f"Run {_runs[-1].name!r} is still active; call end_run() first"
            " or start_run(nested=True)."
        )
    if _experiment_id is None:
        set_experiment("default")
    assert _experiment_id is not None
    tracking = get_workspace().tracking
    parent = _runs[-1].id if _runs else None
    run = tracking.create_run(_experiment_id, name, parent_run_id=parent)
    if tags:
        tracking.set_tags(run.id, tags)
    active = ActiveRun(run.id, run.name)
    _runs.append(active)
    return active


def _save_error(run_id: str, exc: BaseException) -> None:
    """Keep the traceback with the failed run. Problems here must not hide the real error."""
    with contextlib.suppress(Exception):
        text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        get_workspace().tracking.log_text(run_id, text, ERROR_FILE)


def end_run(failed: bool = False) -> None:
    """End the innermost active run."""
    if _runs:
        finished = _runs.pop()
        get_workspace().tracking.finish_run(finished.id, failed=failed)


def _require_run() -> ActiveRun:
    if not _runs:
        raise RuntimeError("No active run. Use `with start_run():` first.")
    return _runs[-1]


def log_param(key: str, value: Any) -> None:
    get_workspace().tracking.log_param(_require_run().id, key, value)


def log_params(params: Mapping[str, Any]) -> None:
    for key, value in params.items():
        log_param(key, value)


def set_tag(key: str, value: Any) -> None:
    """Tag the active run. Tags are labels you can search by, and they can be changed."""
    set_tags({key: value})


def set_tags(tags: Mapping[str, Any]) -> None:
    get_workspace().tracking.set_tags(_require_run().id, tags)


def set_notes(notes: str) -> None:
    """Write a free-text description of the active run (shown on its page)."""
    get_workspace().tracking.set_notes(_require_run().id, notes)


def log_environment() -> None:
    """Record the Python version, platform, git commit, command line and installed packages.

    The packages are saved as ``environment/requirements.txt`` so the run can be recreated later.
    """
    run = _require_run()
    tracking = get_workspace().tracking
    tracking.set_tags(run.id, environment_tags())
    tracking.log_text(run.id, "\n".join(installed_packages()) + "\n", REQUIREMENTS_FILE)


def log_metric(key: str, value: float, step: int = 0) -> None:
    get_workspace().tracking.log_metric(_require_run().id, key, value, step)


def log_artifact(local_path: str | Path, artifact_dir: str = "") -> None:
    get_workspace().tracking.log_artifact(_require_run().id, local_path, artifact_dir)


def log_text(text: str, artifact_file: str) -> str:
    """Save text as an artifact of the active run, e.g. ``log_text("done", "notes/status.txt")``."""
    return get_workspace().tracking.log_text(_require_run().id, text, artifact_file)


def log_dict(data: Mapping[str, Any], artifact_file: str) -> str:
    """Save a dictionary as a JSON artifact of the active run."""
    return get_workspace().tracking.log_dict(_require_run().id, data, artifact_file)


def autolog(enabled: bool = True) -> None:
    """When on, ``log_model`` also records the model's parameters and class. Only estimators
    with ``get_params()`` (such as scikit-learn's) contribute parameters. Nothing is patched."""
    global _autolog_enabled
    _autolog_enabled = enabled


def log_model(model: object, name: str = "model", input_example: Any = None) -> str:
    """Save a model with the active run and return its URI (``runs:/<run_id>/<name>``).

    ``input_example`` is used to infer the model's input signature, saved as ``MLmodel.json``.
    """
    run = _require_run()
    tracking = get_workspace().tracking
    if _autolog_enabled:
        _autolog_model(run.id, model)
    tracking.log_model(run.id, model, name, flavor=signature.flavor_metadata(model, input_example))
    return f"runs:/{run.id}/{name}"


def _autolog_model(run_id: str, model: object) -> None:
    tracking = get_workspace().tracking
    get_params = getattr(model, "get_params", None)
    if callable(get_params):
        logged = tracking.get_run(run_id)
        known = logged.params if logged is not None else {}
        params = get_params(deep=False)
        new = {k: v for k, v in params.items() if k not in known and v is not None}
        for key, value in new.items():
            tracking.log_param(run_id, key, value)
    tracking.set_tags(run_id, {"model.class": type(model).__qualname__})


def search_runs(
    filter_string: str = "",
    experiment: str | None = None,
    order_by: str | None = None,
    descending: bool = False,
    limit: int | None = 100,
) -> list[Run]:
    """Find runs, e.g. ``search_runs("metrics.loss < 0.5 and tags.team = 'data'")``.

    Searches every experiment unless ``experiment`` names one. See ``mlops_lab.search``
    for the filter syntax.
    """
    return get_workspace().tracking.search_runs(
        filter_string, experiment, order_by, descending, limit
    )


def delete_run(run_id: str) -> None:
    """Delete a run and its children. Runs behind a registered model version are refused."""
    get_workspace().tracking.delete_run(run_id)


def rename_experiment(experiment_id: int, new_name: str) -> None:
    get_workspace().tracking.rename_experiment(experiment_id, new_name)


def register_model(source: str, name: str, description: str = "") -> ModelVersion:
    """Add the model at ``source`` to the registry as the next version of ``name``."""
    return get_workspace().registry.register(name, source, description)


def set_alias(name: str, alias: str, version: int) -> None:
    get_workspace().registry.set_alias(name, alias, version)


def promote(
    name: str,
    version: int,
    alias: str = "production",
    metric: str = "accuracy",
    higher_is_better: bool = True,
) -> promotion.PromotionResult:
    """Move ``alias`` to ``version`` only if its run's ``metric`` is better than the current one."""
    return promotion.promote(get_workspace(), name, version, alias, metric, higher_is_better)


def load_model(uri: str) -> Any:
    """Load ``models:/<name>/<version>``, ``models:/<name>@<alias>`` or ``runs:/<id>/<name>``.

    Models are pickles: only load models from a workspace you trust.
    """
    file = get_workspace().registry.resolve_model_file(uri)
    with file.open("rb") as fh:
        return pickle.load(fh)


def log_dataset(path: str | Path, name: str | None = None) -> datasets.Dataset:
    """Copy a CSV into the workspace and fingerprint it. Linked to the active run, if any."""
    run_id = _runs[-1].id if _runs else None
    return datasets.log_dataset(get_workspace(), path, name, run_id)


def validate_dataset(
    name: str, rules: Mapping[str, Mapping[str, Any]]
) -> datasets.ValidationReport:
    return datasets.validate_dataset(get_workspace(), name, rules)


def write_features(
    group: str, entity_key: str, values: Mapping[str, Any], event_time: str | None = None
) -> str:
    return features.write_features(get_workspace(), group, entity_key, values, event_time)


def get_features(group: str, entity_key: str, as_of: str | None = None) -> dict[str, Any] | None:
    return features.get_features(get_workspace(), group, entity_key, as_of)


def register_prompt(name: str, template: str) -> int:
    return llm.register_prompt(get_workspace(), name, template)


def get_prompt(name: str, version: int | None = None) -> dict[str, Any]:
    return llm.get_prompt(get_workspace(), name, version)


def trace(name: str, prompt: str, response: str, latency_ms: float) -> int:
    """Record one model call. Linked to the active run if there is one."""
    run_id = _runs[-1].id if _runs else None
    return llm.record_trace(get_workspace(), name, prompt, response, latency_ms, run_id)


def evaluate(
    cases: Sequence[Mapping[str, str]],
    predict: Callable[[str], str],
    scorer: Callable[[str, str], bool] = llm.exact_match,
) -> llm.EvalResult:
    """Score ``predict`` on test cases. The accuracy is logged to the active run, if any."""
    result = llm.evaluate(cases, predict, scorer)
    if _runs:
        log_metric("accuracy", result.score)
    return result
