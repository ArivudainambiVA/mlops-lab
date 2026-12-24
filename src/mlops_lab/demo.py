"""Sample data for ``mlops-lab demo``.

A tiny linear regression is trained in pure Python (no numpy, no scikit-learn) with a few
learning rates, so the UI has real runs to compare. It uses the public SDK on purpose:
reading this file shows how a training script talks to mlops-lab.
"""

from __future__ import annotations

import csv
import random
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import overload

import mlops_lab as lab

EXPERIMENT = "demo-linear-regression"
LEARNING_RATES = (0.01, 0.05, 0.1, 0.5)
EPOCHS = 50

Data = list[tuple[float, float]]


@dataclass
class LinearModel:
    slope: float = 0.0
    intercept: float = 0.0

    @overload
    def predict(self, x: float) -> float: ...
    @overload
    def predict(self, x: Sequence[float | Sequence[float]]) -> list[float]: ...
    def predict(self, x: float | Sequence[float | Sequence[float]]) -> float | list[float]:
        """Accepts one number, or a list of inputs as sent by ``mlops-lab serve`` and ``predict``
        (each one a number or a one-column row)."""
        if not isinstance(x, Sequence):
            return self.slope * x + self.intercept
        outputs = []
        for row in x:
            (value,) = row if isinstance(row, Sequence) else (row,)
            outputs.append(self.slope * value + self.intercept)
        return outputs


def make_data(seed: int = 7, size: int = 100) -> tuple[Data, Data]:
    """Noisy points on y = 3x + 2, split 80/20 into train and test."""
    rng = random.Random(seed)
    points = [(x, 3 * x + 2 + rng.gauss(0, 0.2)) for x in (rng.random() for _ in range(size))]
    cut = int(size * 0.8)
    return points[:cut], points[cut:]


def mse(model: LinearModel, data: Data) -> float:
    return sum((model.predict(x) - y) ** 2 for x, y in data) / len(data)


def gradient_step(model: LinearModel, data: Data, learning_rate: float) -> None:
    grad_slope = sum(2 * (model.predict(x) - y) * x for x, y in data) / len(data)
    grad_intercept = sum(2 * (model.predict(x) - y) for x, y in data) / len(data)
    model.slope -= learning_rate * grad_slope
    model.intercept -= learning_rate * grad_intercept


def run_demo() -> int:
    """Log one run per learning rate in the SDK's current workspace; returns the run count."""
    train, test = make_data()
    lab.set_experiment(EXPERIMENT)
    for learning_rate in LEARNING_RATES:
        model = LinearModel()
        with lab.start_run(name=f"lr-{learning_rate}"):
            lab.log_params({"learning_rate": learning_rate, "epochs": EPOCHS, "model": "linear"})
            history = []
            for epoch in range(EPOCHS):
                gradient_step(model, train, learning_rate)
                history.append(mse(model, train))
                lab.log_metric("train_loss", history[-1], step=epoch)
            lab.log_metric("test_mse", mse(model, test))
            lab.log_model(model)
            with tempfile.TemporaryDirectory() as folder:
                _log_history(Path(folder) / "loss_history.csv", history)
    return len(LEARNING_RATES)


def _log_history(path: Path, history: list[float]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "train_loss"])
        writer.writerows(enumerate(history))
    lab.log_artifact(path)
