"""Hyperparameter sweeps: try many settings, log each as a child run, keep the best.

``space`` maps each parameter to either a list of values (grid or random choice) or a
``(low, high)`` pair (random sampling only). ``train`` is called with each setting as keyword
arguments and returns a number, or a dict of metrics that must include ``metric``.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from mlops_lab import sdk
from mlops_lab.errors import InvalidInputError


@dataclass(frozen=True)
class Trial:
    index: int
    params: dict[str, Any]
    value: float
    run_id: str


@dataclass(frozen=True)
class SweepResult:
    name: str
    metric: str
    mode: str
    trials: list[Trial]

    @property
    def best(self) -> Trial:
        return _best(self.trials, self.mode)

    @property
    def best_params(self) -> dict[str, Any]:
        return self.best.params


def grid(space: Mapping[str, Any]) -> list[dict[str, Any]]:
    keys = list(space)
    for key in keys:
        if not isinstance(space[key], list) or not space[key]:
            raise InvalidInputError(f"Grid search needs a non-empty list for {key!r}.")
    return [
        dict(zip(keys, combo, strict=True))
        for combo in itertools.product(*(space[k] for k in keys))
    ]


def sample(space: Mapping[str, Any], n_trials: int, seed: int = 0) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    configs = []
    for _ in range(n_trials):
        config: dict[str, Any] = {}
        for key, spec in space.items():
            if isinstance(spec, list) and spec:
                config[key] = rng.choice(spec)
            elif isinstance(spec, tuple) and len(spec) == 2:
                low, high = spec
                if isinstance(low, int) and isinstance(high, int):
                    config[key] = rng.randint(low, high)
                else:
                    config[key] = rng.uniform(float(low), float(high))
            else:
                raise InvalidInputError(f"{key!r} must be a list of values or a (low, high) pair.")
        configs.append(config)
    return configs


def sweep(
    train: Callable[..., Any],
    space: Mapping[str, Any],
    *,
    method: str = "grid",
    n_trials: int | None = None,
    metric: str = "loss",
    mode: str = "min",
    seed: int = 0,
    name: str = "sweep",
) -> SweepResult:
    if mode not in ("min", "max"):
        raise InvalidInputError("mode must be 'min' or 'max'.")
    if method == "grid":
        configs = grid(space)
        configs = configs[:n_trials] if n_trials else configs
    elif method == "random":
        if not n_trials or n_trials < 1:
            raise InvalidInputError("Random search needs n_trials >= 1.")
        configs = sample(space, n_trials, seed)
    else:
        raise InvalidInputError("method must be 'grid' or 'random'.")

    trials: list[Trial] = []
    with sdk.start_run(
        name=name, tags={"sweep": method, "sweep.metric": metric, "sweep.mode": mode}, nested=True
    ):
        sdk.log_params({"trials": len(configs), "method": method})
        for index, config in enumerate(configs):
            with sdk.start_run(name=f"trial-{index}", nested=True) as child:
                sdk.log_params(config)
                value = _record_outcome(train(**config), metric)
                trials.append(Trial(index, config, value, child.id))
        best = _best(trials, mode)
        sdk.log_dict(
            {"params": best.params, "value": best.value, "metric": metric, "trial": best.index},
            "sweep/best.json",
        )
        sdk.set_tags({"sweep.best_trial": str(best.index)})
        sdk.log_metric(f"best_{metric}", best.value)
    return SweepResult(name, metric, mode, trials)


def _record_outcome(outcome: Any, metric: str) -> float:
    if isinstance(outcome, Mapping):
        for key, value in outcome.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                sdk.log_metric(str(key), float(value))
        if metric not in outcome:
            raise InvalidInputError(f"train() returned a dict without {metric!r}.")
        return float(outcome[metric])
    if isinstance(outcome, (int, float)) and not isinstance(outcome, bool):
        sdk.log_metric(metric, float(outcome))
        return float(outcome)
    raise InvalidInputError("train() must return a number or a dict of metrics.")


def _best(trials: list[Trial], mode: str) -> Trial:
    if not trials:
        raise InvalidInputError("The sweep has no trials.")
    pick = min if mode == "min" else max
    return pick(trials, key=lambda trial: trial.value)
