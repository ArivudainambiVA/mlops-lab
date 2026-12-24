"""Pipelines: plain functions marked as steps, run in order and recorded as a tree of runs.

    @lab.step
    def prepare(path): ...

    @lab.step(retries=2)
    def train(data, learning_rate): ...

    @lab.pipeline
    def train_pipeline(path="data.csv", learning_rate=0.1):
        return train(prepare(path), learning_rate)

    train_pipeline.run(learning_rate=0.2)

Steps run eagerly, in the order the function calls them. Each step is a child run. A step's
result is cached (by name, code and arguments) so unchanged steps are skipped on the next run.
Steps that read files that may change should use ``cache=False``.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import pickle
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from mlops_lab import sdk
from mlops_lab.db import utc_now
from mlops_lab.errors import InvalidInputError
from mlops_lab.workspace import CACHE_DIR

_MISSING = object()
_recorders: list[_Recorder] = []


class Step:
    def __init__(self, func: Callable[..., Any], name: str, retries: int, cache: bool) -> None:
        self.func = func
        self.name = name
        self.retries = retries
        self.cache = cache
        functools.update_wrapper(self, func)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not _recorders:  # called outside a pipeline: just a function
            return self.func(*args, **kwargs)
        return _recorders[-1].execute(self, args, kwargs)


class Pipeline:
    def __init__(self, func: Callable[..., Any], name: str) -> None:
        self.func = func
        self.name = name
        functools.update_wrapper(self, func)

    def run(self, **params: Any) -> Any:
        """Run the pipeline with the given parameters. Returns what the function returns."""
        run = sdk.start_run(name=self.name, tags={"pipeline": self.name}, nested=True)
        failed = True
        recorder = _Recorder()
        _recorders.append(recorder)
        try:
            bound = inspect.signature(self.func).bind(**params)
            bound.apply_defaults()
            sdk.log_params(dict(bound.arguments))
            result = self.func(**params)
            failed = False
            return result
        except BaseException as exc:
            sdk._save_error(run.id, exc)
            raise
        finally:
            _recorders.pop()
            sdk.set_tags(
                {
                    "pipeline.steps": ",".join(s["name"] for s in recorder.steps),
                    "pipeline.dag": json.dumps(recorder.dag(), sort_keys=True),
                }
            )
            sdk.end_run(failed=failed)

    def __call__(self, **params: Any) -> Any:
        return self.run(**params)


def step(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    retries: int = 0,
    cache: bool = True,
) -> Any:
    """Mark a function as a pipeline step. Use ``@step`` or ``@step(retries=2, cache=False)``."""

    def wrap(f: Callable[..., Any]) -> Step:
        return Step(f, name or f.__name__, max(0, retries), cache)

    return wrap(func) if func is not None else wrap


def pipeline(func: Callable[..., Any] | None = None, *, name: str | None = None) -> Any:
    """Mark a function as a pipeline. Use ``@pipeline`` or ``@pipeline(name="train")``."""

    def wrap(f: Callable[..., Any]) -> Pipeline:
        return Pipeline(f, name or f.__name__)

    return wrap(func) if func is not None else wrap


def run_pipeline(target: Pipeline, **params: Any) -> Any:
    if not isinstance(target, Pipeline):
        raise InvalidInputError("run_pipeline() needs a function decorated with @pipeline.")
    return target.run(**params)


class _Recorder:
    """Keeps the steps of one pipeline run: their run ids and which steps feed which."""

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []
        self._owners: dict[int, str] = {}
        self._keep_alive: list[Any] = []

    def execute(self, step_obj: Step, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        deps = sorted(
            {self._owners[id(v)] for v in [*args, *kwargs.values()] if id(v) in self._owners}
        )
        key = _cache_key(step_obj, args, kwargs) if step_obj.cache else None
        tags = {"step": step_obj.name, "depends_on": ",".join(deps)}
        cached = False
        with sdk.start_run(name=step_obj.name, tags=tags, nested=True) as run:
            output = _load_cached(key) if key else _MISSING
            if output is not _MISSING:
                cached = True
                sdk.set_tags({"step.cached": "true"})
            else:
                output = self._attempt(step_obj, args, kwargs)
                if key:
                    _save_cached(key, output)
                    sdk.set_tags({"step.cached": "false"})
        self.steps.append(
            {"name": step_obj.name, "run_id": run.id, "depends_on": deps, "cached": cached}
        )
        if not isinstance(output, (type(None), bool, int, float, str, bytes)):
            self._owners[id(output)] = step_obj.name
            self._keep_alive.append(output)  # so the id is not reused by another object
        return output

    @staticmethod
    def _attempt(step_obj: Step, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        attempts = step_obj.retries + 1
        for attempt in range(1, attempts + 1):
            try:
                result = step_obj.func(*args, **kwargs)
            except Exception:
                if attempt == attempts:
                    raise
                continue
            if attempt > 1:
                sdk.set_tags({"step.attempts": str(attempt)})
            return result
        raise AssertionError("unreachable")  # pragma: no cover

    def dag(self) -> dict[str, list[str]]:
        graph: dict[str, list[str]] = {}
        for item in self.steps:
            graph.setdefault(item["name"], [])
            graph[item["name"]] = sorted(set(graph[item["name"]]) | set(item["depends_on"]))
        return graph


def _cache_key(step_obj: Step, args: Sequence[Any], kwargs: dict[str, Any]) -> str | None:
    try:
        source = inspect.getsource(step_obj.func)
    except (OSError, TypeError):
        source = step_obj.func.__qualname__
    try:
        payload = pickle.dumps((step_obj.name, source, tuple(args), sorted(kwargs.items())))
    except Exception:  # arguments that cannot be pickled cannot be cached
        return None
    return hashlib.sha256(payload).hexdigest()


def _cache_file(key: str) -> Path:
    return sdk.get_workspace().home / CACHE_DIR / f"{key}.pkl"


def _load_cached(key: str | None) -> Any:
    if key is None:
        return _MISSING
    workspace = sdk.get_workspace()
    with workspace.db.connect() as conn:
        row = conn.execute("SELECT 1 FROM step_cache WHERE cache_key = ?", (key,)).fetchone()
    if row is None or not _cache_file(key).is_file():
        return _MISSING
    try:
        return pickle.loads(_cache_file(key).read_bytes())
    except Exception:  # damaged, or its class has moved: run the step again
        return _MISSING


def _save_cached(key: str, output: Any) -> None:
    try:
        data = pickle.dumps(output)
    except Exception:  # outputs that cannot be pickled are simply not cached
        return
    path = _cache_file(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    with sdk.get_workspace().db.connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO step_cache (cache_key, artifact, created_at) VALUES (?, ?, ?)",
            (key, path.name, utc_now()),
        )


def clear_cache() -> int:
    """Delete every cached step result. Returns how many were removed."""
    workspace = sdk.get_workspace()
    with workspace.db.connect() as conn:
        removed = conn.execute("DELETE FROM step_cache").rowcount
    folder = workspace.home / CACHE_DIR
    for path in folder.glob("*.pkl") if folder.is_dir() else []:
        path.unlink()
    return int(removed)


def pipeline_runs(workspace: Any, limit: int = 50) -> list[Any]:
    """Top-level runs created by ``@pipeline`` functions, newest first."""
    runs = workspace.tracking.list_runs(limit=None)
    return [r for r in runs if "pipeline" in r.tags and r.parent_run_id is None][:limit]


def summarize(workspace: Any, run: Any) -> dict[str, Any]:
    """Counts for the progress bar of one pipeline run."""
    steps = workspace.tracking.list_child_runs(run.id)
    return {
        "run": run,
        "steps": steps,
        "total": len(steps),
        "done": sum(1 for s in steps if s.status == "FINISHED"),
        "cached": sum(1 for s in steps if s.tags.get("step.cached") == "true"),
        "failed": sum(1 for s in steps if s.status == "FAILED"),
        "state": run.status,
    }
