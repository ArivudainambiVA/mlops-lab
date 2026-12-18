from __future__ import annotations

from typing import Any

from mlops_lab import demo
from mlops_lab.workspace import Workspace


def test_demo_logs_runs_with_metrics_params_and_artifacts(lab: Any, workspace: Workspace) -> None:
    assert demo.run_demo() == len(demo.LEARNING_RATES)

    (experiment,) = workspace.tracking.list_experiments()
    assert experiment.name == demo.EXPERIMENT
    runs = workspace.tracking.list_runs(experiment.id)
    assert len(runs) == len(demo.LEARNING_RATES)
    for run in runs:
        assert run.status == "FINISHED"
        assert {"learning_rate", "epochs"} <= set(run.params)
        assert {"train_loss", "test_mse"} <= set(run.metrics)
        assert workspace.tracking.list_artifacts(run.id) == [
            "loss_history.csv",
            "model/MLmodel.json",
            "model/model.pkl",
        ]
        assert len(workspace.tracking.metric_history(run.id, "train_loss")) == demo.EPOCHS


def test_higher_learning_rate_trains_a_better_model(lab: Any, workspace: Workspace) -> None:
    demo.run_demo()
    by_rate = {
        float(r.params["learning_rate"]): r.metrics["test_mse"]
        for r in workspace.tracking.list_runs()
    }
    assert by_rate[0.5] < by_rate[0.01]
    assert by_rate[0.5] < 0.1


def test_a_demo_model_can_be_registered_and_loaded(lab: Any, workspace: Workspace) -> None:
    demo.run_demo()
    best = min(workspace.tracking.list_runs(), key=lambda r: r.metrics["test_mse"])
    lab.register_model(f"runs:/{best.id}/model", "house-price")
    lab.set_alias("house-price", "production", 1)
    model = lab.load_model("models:/house-price@production")
    assert abs(model.predict(0.5) - 3.5) < 0.3
