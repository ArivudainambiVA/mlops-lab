from __future__ import annotations

from typing import Any

import pytest
from doubler import Doubler
from fastapi.testclient import TestClient

from mlops_lab import monitoring, serving
from mlops_lab.errors import InvalidInputError
from mlops_lab.workspace import Workspace


@pytest.fixture
def production_uri(lab: Any) -> str:
    with lab.start_run(name="double"):
        uri = lab.log_model(Doubler(), input_example=[[1.0, 2.0]])
        lab.log_metric("accuracy", 0.9)
    version = lab.register_model(uri, "doubler")
    lab.set_alias("doubler", "production", version.version)
    return "models:/doubler@production"


def test_health_and_invocations(workspace: Workspace, production_uri: str) -> None:
    client = TestClient(serving.create_serving_app(workspace, production_uri))
    assert client.get("/health").json()["status"] == "ok"
    response = client.post("/invocations", json={"inputs": [[1, 2], [3, 4]]})
    assert response.json() == {"predictions": [6, 14]}


def test_every_call_is_recorded_for_monitoring(workspace: Workspace, production_uri: str) -> None:
    client = TestClient(serving.create_serving_app(workspace, production_uri))
    client.post("/invocations", json={"inputs": [[1, 1]]})
    client.post("/invocations", json={"inputs": [[2, 2]]})
    summary = monitoring.prediction_summary(workspace, "doubler")
    assert summary["count"] == 2
    assert summary["recent"][0]["version"] == 1


def test_bad_requests_get_400(workspace: Workspace, production_uri: str) -> None:
    client = TestClient(serving.create_serving_app(workspace, production_uri))
    assert client.post("/invocations", json={"nope": 1}).status_code == 400
    broken = client.post("/invocations", json={"inputs": [["a", "b"]]})
    assert broken.status_code == 400
    assert "Prediction failed" in broken.json()["detail"]


def test_batch_predict_works_with_run_uris(lab: Any, workspace: Workspace) -> None:
    with lab.start_run():
        uri = lab.log_model(Doubler())
    run_uri = f"runs:/{uri.split('/')[1]}/model"
    assert serving.batch_predict(workspace, run_uri, [[1, 1], [2, 0]]) == [4, 4]


def test_a_model_without_predict_is_refused(lab: Any, workspace: Workspace) -> None:
    with lab.start_run():
        uri = lab.log_model({"weights": [1, 2]})
    with pytest.raises(InvalidInputError, match="no predict"):
        serving.load_model(workspace, uri)
