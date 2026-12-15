"""The Python API used from scripts and notebooks. It mirrors MLflow's vocabulary
(experiments, runs, params, metrics, artifacts, aliases) so skills carry over."""

from __future__ import annotations

import pickle
from pathlib import Path
from types import TracebackType
from typing import Any

from mlops_lab.models import ModelVersion
from mlops_lab.workspace import Workspace

_workspace: Workspace | None = None
_experiment_id: int | None = None
_active_run: ActiveRun | None = None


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
    """End any active run and release the workspace. It is reopened on next use."""
    global _workspace, _experiment_id
    end_run()
    if _workspace is not None:
        _workspace.close()
    _workspace, _experiment_id = None, None


def set_experiment(name: str) -> None:
    """Choose the experiment new runs are filed under, creating it if needed."""
    global _experiment_id
    _experiment_id = get_workspace().tracking.get_or_create_experiment(name).id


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
        end_run(failed=exc_type is not None)


def start_run(name: str | None = None) -> ActiveRun:
    global _active_run
    if _active_run is not None:
        raise RuntimeError(f"Run {_active_run.name!r} is still active; call end_run() first.")
    if _experiment_id is None:
        set_experiment("default")
    assert _experiment_id is not None
    run = get_workspace().tracking.create_run(_experiment_id, name)
    _active_run = ActiveRun(run.id, run.name)
    return _active_run


def end_run(failed: bool = False) -> None:
    global _active_run
    if _active_run is not None:
        get_workspace().tracking.finish_run(_active_run.id, failed=failed)
        _active_run = None


def _require_run() -> ActiveRun:
    if _active_run is None:
        raise RuntimeError("No active run. Use `with start_run():` first.")
    return _active_run


def log_param(key: str, value: Any) -> None:
    get_workspace().tracking.log_param(_require_run().id, key, value)


def log_params(params: dict[str, Any]) -> None:
    for key, value in params.items():
        log_param(key, value)


def log_metric(key: str, value: float, step: int = 0) -> None:
    get_workspace().tracking.log_metric(_require_run().id, key, value, step)


def log_artifact(local_path: str | Path, artifact_dir: str = "") -> None:
    get_workspace().tracking.log_artifact(_require_run().id, local_path, artifact_dir)


def log_model(model: object, name: str = "model") -> str:
    """Save a model with the active run and return its URI (``runs:/<run_id>/<name>``)."""
    run = _require_run()
    get_workspace().tracking.log_model(run.id, model, name)
    return f"runs:/{run.id}/{name}"


def register_model(source: str, name: str, description: str = "") -> ModelVersion:
    """Add the model at ``source`` to the registry as the next version of ``name``."""
    return get_workspace().registry.register(name, source, description)


def set_alias(name: str, alias: str, version: int) -> None:
    get_workspace().registry.set_alias(name, alias, version)


def load_model(uri: str) -> Any:
    """Load ``models:/<name>/<version>``, ``models:/<name>@<alias>`` or ``runs:/<id>/<name>``.

    Models are pickles: only load models from a workspace you trust.
    """
    file = get_workspace().registry.resolve_model_file(uri)
    with file.open("rb") as fh:
        return pickle.load(fh)
