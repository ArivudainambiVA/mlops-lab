from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from doubler import Doubler
from fastapi.testclient import TestClient

from mlops_lab import datasets, features, llm, pipelines, serving
from mlops_lab.server.app import create_app
from mlops_lab.workspace import Workspace


@pytest.fixture
def seeded(lab: Any, workspace: Workspace, tmp_path: Path) -> dict[str, str]:
    """A workspace with one of everything: runs, a sweep, a pipeline, a model, data and traces."""
    lab.set_experiment("churn")
    with lab.start_run(name="baseline", tags={"team": "data"}) as baseline:
        lab.log_params({"lr": 0.1})
        lab.log_metric("accuracy", 0.9)
        uri = lab.log_model(Doubler(), input_example=[[1.0, 2.0]])
    version = lab.register_model(uri, "churn")
    lab.set_alias("churn", "production", version.version)

    @lab.step
    def prepare(x: int) -> list[int]:
        return [x, x]

    @lab.pipeline(name="nightly")
    def nightly(x: int = 1) -> list[int]:
        return prepare(x)

    nightly.run(x=2)
    lab.sweep(lambda lr: {"loss": lr}, {"lr": [0.1, 0.2]}, name="tuning")

    csv_path = tmp_path / "churn.csv"
    csv_path.write_text("age,plan\n25,basic\n40,premium\n", encoding="utf-8")
    datasets.log_dataset(workspace, csv_path, "churn")
    features.write_features(workspace, "customers", "c1", {"orders": 3}, "2024-01-01T00:00:00")
    llm.register_prompt(workspace, "qa", "Answer: {question}")
    llm.record_trace(workspace, "qa", "Answer: why", "because", 12.0)
    serving.record_prediction(workspace, "models:/churn@production", [[1, 2]], [6], 1.5)

    experiment = workspace.tracking.find_experiment("churn")
    (pipeline,) = pipelines.pipeline_runs(workspace)
    return {
        "run_id": baseline.id,
        "experiment_id": str(experiment.id),  # type: ignore[union-attr]
        "pipeline_id": pipeline.id,
    }


@pytest.fixture
def client(workspace: Workspace, seeded: dict[str, str]) -> Iterator[TestClient]:
    with TestClient(create_app(workspace), base_url="http://localhost") as c:
        yield c


def test_every_page_renders(client: TestClient, seeded: dict[str, str]) -> None:
    pages = [
        "/",
        "/experiments",
        f"/experiments/{seeded['experiment_id']}",
        f"/experiments/{seeded['experiment_id']}?q=metrics.accuracy >= 0.5",
        f"/runs/{seeded['run_id']}",
        "/pipelines",
        f"/pipelines/{seeded['pipeline_id']}",
        "/models",
        "/models/churn",
        "/monitoring",
        "/monitoring?reference=churn&current=churn&threshold=0.2",
        "/datasets",
        "/datasets/churn",
        "/features",
        "/features?group=customers&entity=c1",
        "/llm",
        "/audit",
        "/learn",
        "/lab",
        "/export",
    ]
    for page in pages:
        response = client.get(page)
        assert response.status_code == 200, page


def test_overview_shows_the_new_sections(client: TestClient) -> None:
    html = client.get("/").text
    for text in ("Pipeline execution", "Activity", "Predictions served", "nightly"):
        assert text in html


def test_pipeline_page_shows_the_step_graph(client: TestClient, seeded: dict[str, str]) -> None:
    html = client.get(f"/pipelines/{seeded['pipeline_id']}").text
    assert "prepare" in html
    assert "Steps" in html


def test_monitoring_page_reports_drift_and_served_models(client: TestClient) -> None:
    html = client.get("/monitoring").text
    assert "churn" in html and "calls" in html
    assert "Log at least two datasets" in html


def test_experiment_search_filters_runs(client: TestClient, seeded: dict[str, str]) -> None:
    found = client.get(
        f"/experiments/{seeded['experiment_id']}", params={"q": "metrics.accuracy >= 0.5"}
    )
    assert "baseline" in found.text
    empty = client.get(
        f"/experiments/{seeded['experiment_id']}", params={"q": "metrics.accuracy < 0.1"}
    )
    assert "No runs match this view" in empty.text
    assert (
        client.get(f"/experiments/{seeded['experiment_id']}", params={"q": "nonsense"}).status_code
        == 400
    )


def test_create_and_rename_an_experiment(client: TestClient, workspace: Workspace) -> None:
    created = client.post("/experiments", data={"name": "fresh"}, follow_redirects=False)
    assert created.status_code == 303
    experiment = workspace.tracking.find_experiment("fresh")
    assert experiment is not None
    assert created.headers["location"] == f"/experiments/{experiment.id}"
    client.post(f"/experiments/{experiment.id}/rename", data={"name": "renamed"})
    assert workspace.tracking.find_experiment("renamed") is not None
    client.post(f"/experiments/{experiment.id}/tags", data={"key": "owner", "value": "ml"})
    assert workspace.tracking.get_experiment(experiment.id).tags == {"owner": "ml"}  # type: ignore[union-attr]


def test_notes_and_tags_on_a_run(
    client: TestClient, workspace: Workspace, seeded: dict[str, str]
) -> None:
    run_id = seeded["run_id"]
    client.post(f"/runs/{run_id}/notes", data={"notes": "best so far"})
    client.post(f"/runs/{run_id}/tags", data={"key": "stage", "value": "review"})
    stored = workspace.tracking.get_run(run_id)
    assert stored is not None
    assert stored.notes == "best so far"
    assert stored.tags["stage"] == "review"


def test_deleting_a_run_from_the_ui(client: TestClient, lab: Any, workspace: Workspace) -> None:
    with lab.start_run(name="throwaway") as run:
        lab.log_metric("loss", 1.0)
    response = client.post(f"/runs/{run.id}/delete", follow_redirects=False)
    assert response.status_code == 303
    assert workspace.tracking.get_run(run.id) is None


def test_a_registered_run_cannot_be_deleted_from_the_ui(
    client: TestClient, seeded: dict[str, str]
) -> None:
    response = client.post(f"/runs/{seeded['run_id']}/delete")
    assert response.status_code == 400
    assert "remove it from the registry first" in response.text


def test_promotion_from_the_model_page(client: TestClient) -> None:
    response = client.post(
        "/models/churn/promote",
        data={"version": "1", "metric": "accuracy", "alias": "production"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert "already" in response.headers["location"]
    page = client.get(response.headers["location"]).text
    assert "already" in page


def test_dataset_upload_and_validation(client: TestClient, workspace: Workspace) -> None:
    upload = client.post(
        "/datasets",
        data={"name": "fresh"},
        files={"file": ("fresh.csv", b"age,plan\n30,basic\n", "text/csv")},
        follow_redirects=False,
    )
    assert upload.status_code == 303
    assert datasets.get_dataset(workspace, "fresh").row_count == 1

    checked = client.post("/datasets/churn/validate", data={"rules": "age number 0 100\nplan text"})
    assert "pass the rules" in checked.text
    failing = client.post("/datasets/churn/validate", data={"rules": "age number 0 30"})
    assert "problem(s)" in failing.text and "above 30" in failing.text
    assert client.post("/datasets/churn/validate", data={"rules": "age banana"}).status_code == 400


def test_features_can_be_written_and_read(client: TestClient, workspace: Workspace) -> None:
    response = client.post(
        "/features",
        data={"group": "customers", "entity": "c2", "values": '{"orders": 5}'},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert features.get_features(workspace, "customers", "c2") == {"orders": 5}
    assert (
        client.post("/features", data={"group": "g", "entity": "e", "values": "[1]"}).status_code
        == 400
    )
    assert (
        client.post("/features", data={"group": "g", "entity": "e", "values": "nope"}).status_code
        == 400
    )


def test_prompts_can_be_registered_from_the_ui(client: TestClient, workspace: Workspace) -> None:
    client.post("/llm/prompts", data={"name": "qa", "template": "Be brief: {question}"})
    assert llm.get_prompt(workspace, "qa")["version"] == 2


def test_export_downloads_a_zip(client: TestClient) -> None:
    response = client.get("/export")
    assert response.headers["content-type"] == "application/zip"
    assert response.content[:2] == b"PK"


def test_json_endpoints(client: TestClient, seeded: dict[str, str]) -> None:
    runs = client.get("/api/runs", params={"filter": "tags.team = 'data'"}).json()
    assert [r["name"] for r in runs] == ["baseline"]
    assert len(client.get("/api/datasets").json()) == 1
    audit_entries = client.get("/api/audit", params={"limit": 5}).json()
    assert audit_entries and "action" in audit_entries[0]
    lineage = client.get("/api/models/churn/versions/1/lineage").json()
    assert lineage["aliases"] == ["production"]
    assert lineage["predictions_served"] == 1
    assert client.get("/api/models/churn/versions/9/lineage").status_code == 404
    assert client.get("/api/audit", params={"limit": 0}).status_code == 422


def test_learn_page_maps_the_concepts(client: TestClient) -> None:
    html = client.get("/learn").text
    assert "MLflow" in html
    assert "Track your first run" in html


@pytest.mark.parametrize("filename", ["../escaped.csv", "..\\escaped.csv", ".."])
def test_upload_file_names_cannot_leave_the_upload_folder(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(uploads))
    response = client.post(
        "/datasets",
        data={"name": "safe"},
        files={"file": (filename, b"a\n1\n", "text/csv")},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert list(uploads.iterdir()) == []


def test_upload_that_is_not_utf8_is_a_bad_request(client: TestClient) -> None:
    latin = "name\ncafé\n".encode("latin-1")
    response = client.post("/datasets", files={"file": ("latin.csv", latin, "text/csv")})
    assert response.status_code == 400
    assert "UTF-8" in response.text


def test_saving_features_returns_to_the_same_group(client: TestClient) -> None:
    response = client.post(
        "/features", data={"group": "a&b", "entity": " c 1 ", "values": '{"orders": 7}'}
    )
    assert response.url.params["group"] == "a&b"
    assert "No values were known" not in response.text
    assert "/features?group=a%26b" in response.text


def test_tagging_a_missing_experiment_is_not_found(client: TestClient) -> None:
    response = client.post("/experiments/999/tags", data={"key": "k", "value": "v"})
    assert response.status_code == 404


def test_export_cleans_up_its_temporary_copy(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "exports"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    assert client.get("/export").status_code == 200
    assert list(folder.iterdir()) == []
