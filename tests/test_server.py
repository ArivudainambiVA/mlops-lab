from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mlops_lab.models import Run
from mlops_lab.server.app import create_app
from mlops_lab.workspace import Workspace


def _seed(workspace: Workspace, tmp_path: Path) -> list[Run]:
    """Two finished runs in one experiment, each with a model and a file."""
    tracking = workspace.tracking
    experiment = tracking.get_or_create_experiment("churn")
    runs = []
    for lr in (0.1, 0.5):
        run = tracking.create_run(experiment.id, f"lr-{lr}")
        tracking.log_param(run.id, "lr", lr)
        tracking.log_param(run.id, "epochs", 3)
        for step in range(3):
            tracking.log_metric(run.id, "loss", 1 / (step + 1) / (lr * 10), step)
        tracking.log_model(run.id, {"lr": lr})
        notes = tmp_path / f"notes-{lr}.txt"
        notes.write_text(f"notes {lr}")
        tracking.log_artifact(run.id, notes)
        tracking.finish_run(run.id)
        runs.append(tracking.get_run(run.id))
    return [r for r in runs if r is not None]


@pytest.fixture
def runs(workspace: Workspace, tmp_path: Path) -> list[Run]:
    return _seed(workspace, tmp_path)


@pytest.fixture
def client(workspace: Workspace) -> Iterator[TestClient]:
    with TestClient(create_app(workspace), base_url="http://localhost") as c:
        yield c


def test_empty_workspace_pages_render_with_hints(client: TestClient) -> None:
    assert "mlops-lab demo" in client.get("/").text
    assert "No experiments yet" in client.get("/experiments").text
    assert "No registered models yet" in client.get("/models").text


def test_all_pages_render_with_data(client: TestClient, runs: list[Run]) -> None:
    first, second = runs
    pages = [
        "/",
        "/experiments",
        f"/experiments/{first.experiment_id}",
        f"/runs/{first.id}",
        f"/compare?run={first.id}&run={second.id}",
        "/models",
        "/lab",
        "/static/style.css",
    ]
    for page in pages:
        response = client.get(page)
        assert response.status_code == 200, page


def test_experiment_page_lists_runs_params_and_metrics(client: TestClient, runs: list[Run]) -> None:
    html = client.get(f"/experiments/{runs[0].experiment_id}").text
    assert "lr-0.1" in html
    assert "lr-0.5" in html
    assert "Parameters" in html
    assert "loss" in html


def test_run_page_shows_charts_artifacts_and_register_form(
    client: TestClient, runs: list[Run]
) -> None:
    html = client.get(f"/runs/{runs[0].id}").text
    assert "<svg" in html
    assert "notes-0.1.txt" in html
    assert f'action="/runs/{runs[0].id}/register"' in html


def test_compare_highlights_differing_params(client: TestClient, runs: list[Run]) -> None:
    html = client.get(f"/compare?run={runs[0].id}&run={runs[1].id}").text
    assert html.count('class="diff"') == 1  # lr differs, epochs does not


def test_compare_needs_a_sensible_number_of_runs(client: TestClient, runs: list[Run]) -> None:
    assert client.get("/compare").status_code == 400
    too_many = "&".join(f"run={runs[0].id}{i}" for i in range(7))
    assert client.get(f"/compare?{too_many}").status_code == 400


def test_register_and_promote_through_the_ui(
    client: TestClient, workspace: Workspace, runs: list[Run]
) -> None:
    response = client.post(f"/runs/{runs[1].id}/register", data={"name": "churn", "model": "model"})
    assert response.status_code == 200  # redirected to the model page
    assert "v1" in response.text

    client.post("/models/churn/aliases", data={"alias": "production", "version": "1"})
    model = workspace.registry.get_model("churn")
    assert model is not None
    assert model.versions[0].aliases == ("production",)
    assert "production" in client.get("/models").text

    client.post("/models/churn/aliases/production/delete")
    refreshed = workspace.registry.get_model("churn")
    assert refreshed is not None
    assert refreshed.versions[0].aliases == ()


def test_user_mistakes_become_error_pages(client: TestClient, runs: list[Run]) -> None:
    assert client.get("/runs/" + "0" * 32).status_code == 404
    assert client.get("/experiments/999").status_code == 404
    assert client.get("/models/nope").status_code == 404
    assert client.get("/experiments/abc").status_code == 422  # not a number

    bad_name = client.post(f"/runs/{runs[0].id}/register", data={"name": "no spaces allowed"})
    assert bad_name.status_code == 400
    assert "Model name" in bad_name.text

    client.post(f"/runs/{runs[0].id}/register", data={"name": "churn"})
    assert (
        client.post("/models/churn/aliases", data={"alias": "x", "version": "9"}).status_code == 404
    )


def test_artifacts_download_as_attachments(client: TestClient, runs: list[Run]) -> None:
    response = client.get(f"/runs/{runs[0].id}/artifacts/notes-0.1.txt")
    assert response.status_code == 200
    assert response.text == "notes 0.1"
    assert response.headers["content-disposition"].startswith("attachment")
    assert client.get(f"/runs/{runs[0].id}/artifacts/missing.txt").status_code == 404


def test_artifact_paths_cannot_escape(client: TestClient, runs: list[Run], tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_text("secret")
    for path in ("..%2F..%2Fsecret.txt", "%2E%2E/%2E%2E/secret.txt"):
        response = client.get(f"/runs/{runs[0].id}/artifacts/{path}")
        assert response.status_code in (400, 404)
        assert "secret" not in response.text


def test_html_in_run_names_is_escaped(client: TestClient, workspace: Workspace) -> None:
    experiment = workspace.tracking.get_or_create_experiment("xss")
    workspace.tracking.create_run(experiment.id, "<script>alert(1)</script>")
    html = client.get(f"/experiments/{experiment.id}").text
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_foreign_host_headers_are_rejected(workspace: Workspace) -> None:
    app = create_app(workspace)
    with TestClient(app, base_url="http://evil.example") as client:
        assert client.get("/").status_code == 403


def test_host_check_can_be_disabled_for_network_use(workspace: Workspace) -> None:
    with TestClient(create_app(workspace, allowed_hosts=None), base_url="http://lan-box") as client:
        assert client.get("/").status_code == 200


def test_cross_origin_posts_are_rejected(
    client: TestClient, runs: list[Run], workspace: Workspace
) -> None:
    run_id = runs[0].id
    blocked = client.post(
        f"/runs/{run_id}/register",
        data={"name": "churn"},
        headers={"origin": "http://evil.example"},
    )
    assert blocked.status_code == 403
    assert workspace.registry.get_model("churn") is None

    allowed = client.post(
        f"/runs/{run_id}/register", data={"name": "churn"}, headers={"origin": "http://localhost"}
    )
    assert allowed.status_code == 200
    assert workspace.registry.get_model("churn") is not None


def test_no_api_docs_are_exposed(client: TestClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_api_lists_experiments_and_runs(client: TestClient, runs: list[Run]) -> None:
    experiments = client.get("/api/experiments").json()
    assert [e["name"] for e in experiments] == ["churn"]

    everything = client.get("/api/runs").json()
    assert {r["name"] for r in everything} == {"lr-0.1", "lr-0.5"}
    assert everything[0]["params"]["epochs"] == "3"


def test_api_search_filters_sorts_and_limits(client: TestClient, runs: list[Run]) -> None:
    by_param = client.get("/api/runs", params={"filter": "params.lr = 0.5"}).json()
    assert [r["name"] for r in by_param] == ["lr-0.5"]

    limited = client.get("/api/runs", params={"order_by": "metrics.loss", "limit": 1}).json()
    assert len(limited) == 1


def test_api_run_detail_includes_artifacts(client: TestClient, runs: list[Run]) -> None:
    detail = client.get(f"/api/runs/{runs[0].id}").json()
    assert detail["name"] == "lr-0.1"
    assert "notes-0.1.txt" in detail["artifacts"]


def test_api_models_list_registered_models(client: TestClient, runs: list[Run]) -> None:
    assert client.get("/api/models").json() == []
    client.post(f"/runs/{runs[0].id}/register", data={"name": "churn"})
    models = client.get("/api/models").json()
    assert [m["name"] for m in models] == ["churn"]
    assert models[0]["versions"][0]["version"] == 1


def test_api_errors_are_json(client: TestClient, runs: list[Run]) -> None:
    missing = client.get("/api/runs/" + "0" * 32)
    assert missing.status_code == 404
    assert "does not exist" in missing.json()["detail"]

    bad_filter = client.get("/api/runs", params={"filter": "loss ~ 1"})
    assert bad_filter.status_code == 400
    assert "Cannot read" in bad_filter.json()["detail"]

    assert client.get("/api/runs", params={"limit": 0}).status_code == 422
