"""AI help, tested against a fake Ollama that speaks the same HTTP. No model is needed."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mlops_lab import assistant, cli, ollama
from mlops_lab.errors import AIError, InvalidInputError
from mlops_lab.models import FINISHED, Run
from mlops_lab.server.app import create_app
from mlops_lab.workspace import Workspace


class FakeOllama:
    def __init__(self) -> None:
        self.models = ["nomic-embed-text:latest", "tiny:1b"]
        self.answer = "It went well."
        self.code = 200
        self.requests: list[dict[str, Any]] = []

    def will_search(self, *conditions: tuple[str, str, str]) -> None:
        rows = [{"field": f, "op": o, "value": v} for f, o, v in conditions]
        self.answer = json.dumps({"conditions": rows})


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeOllama]:
    state = FakeOllama()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._reply(200, {"models": [{"name": name} for name in state.models]})

        def do_POST(self) -> None:
            size = int(self.headers["Content-Length"])
            state.requests.append(json.loads(self.rfile.read(size)))
            self._reply(state.code, {"response": state.answer})

        def _reply(self, code: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ollama._status_cache.clear()
    monkeypatch.setenv("MLOPS_LAB_AI_URL", f"http://127.0.0.1:{server.server_port}")
    yield state
    server.shutdown()
    server.server_close()
    ollama._status_cache.clear()


@pytest.fixture
def runs(lab: Any) -> dict[str, str]:
    """Three runs where a larger learning rate is better, and one that failed."""
    lab.set_experiment("house")
    ids = {}
    for rate, loss in ((0.01, 0.9), (0.1, 0.4), (0.5, 0.2)):
        with lab.start_run(name=f"lr-{rate}", tags={"team": "data science"}) as run:
            lab.log_params({"lr": rate, "epochs": 5})
            lab.log_metric("train_loss", loss / 2)
            lab.log_metric("test_loss", loss)
        ids[run.name] = run.id
    with pytest.raises(ValueError), lab.start_run(name="broken") as run:
        float("unknown")
    ids["broken"] = run.id
    return ids


# -- the client --------------------------------------------------------------


def test_the_first_model_that_can_write_is_used(fake: FakeOllama) -> None:
    assert ollama.status() == ollama.Status(True, "tiny:1b")


def test_a_chosen_model_must_be_installed(
    fake: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLOPS_LAB_AI_MODEL", "big:70b")
    assert "ollama pull big:70b" in ollama.status().reason


def test_reasons_say_what_to_do(fake: FakeOllama, monkeypatch: pytest.MonkeyPatch) -> None:
    fake.models = []
    assert "ollama pull" in ollama.status().reason
    monkeypatch.setenv("MLOPS_LAB_AI_URL", "http://127.0.0.1:1")
    assert "Ollama is not running" in ollama.status().reason
    monkeypatch.setenv("MLOPS_LAB_AI_URL", "file:///etc/passwd")
    assert "http://" in ollama.status().reason


def test_reasoning_is_removed_and_empty_or_failed_answers_are_errors(fake: FakeOllama) -> None:
    fake.answer = "<think>hmm\nhmm</think> Fine."
    assert ollama.generate("hi") == ("Fine.", "tiny:1b")
    fake.answer = "  "
    with pytest.raises(AIError, match="empty answer"):
        ollama.generate("hi")
    fake.code = 500
    with pytest.raises(AIError, match="500"):
        ollama.generate("hi")


# -- search ------------------------------------------------------------------


def test_a_question_becomes_a_checked_filter(
    lab: Any, fake: FakeOllama, runs: dict[str, str]
) -> None:
    fake.will_search(("metrics.test_loss", "<", "0.5"), ("tags.team", "=", "data science"))
    answer = lab.ai.search("good runs from the data science team")
    assert answer.filter == "metrics.test_loss < 0.5 and tags.team = 'data science'"
    assert {run.name for run in answer.runs} == {"lr-0.1", "lr-0.5"}

    # The model is only offered fields that exist.
    kinds = fake.requests[0]["format"]["properties"]["conditions"]["items"]["anyOf"]
    offered = {
        f: k["properties"]["op"]["enum"] for k in kinds for f in k["properties"]["field"]["enum"]
    }
    assert {"params.lr", "metrics.test_loss", "tags.team", "attributes.status"} <= set(offered)
    assert "<" in offered["params.lr"]
    assert offered["tags.team"] == offered["attributes.status"] == ["=", "!="]


@pytest.mark.parametrize(
    "condition",
    [
        ("metrics.invented", "<", "1"),
        ("metrics.test_loss", "or", "1"),
        ("metrics.test_loss", "<", "low"),
        ("attributes.status", "=", "exploded"),
        ("attributes.status", ">", "FINISHED"),
        ("tags.team", "=", ""),
    ],
)
def test_answers_that_make_no_sense_are_refused(
    lab: Any, fake: FakeOllama, runs: dict[str, str], condition: tuple[str, str, str]
) -> None:
    fake.will_search(condition)
    with pytest.raises(AIError):
        lab.ai.search("something")


def test_a_value_cannot_smuggle_in_another_clause(
    lab: Any, fake: FakeOllama, runs: dict[str, str]
) -> None:
    fake.will_search(("tags.team", "=", "x' and attributes.status = 'FINISHED"))
    assert lab.ai.search("odd").runs == []


def test_questions_without_an_answer_do_not_return_every_run(
    lab: Any, fake: FakeOllama, runs: dict[str, str]
) -> None:
    fake.will_search()
    with pytest.raises(InvalidInputError, match="could not be turned into a search"):
        lab.ai.search("hello")
    fake.answer = "sorry, I cannot"
    with pytest.raises(AIError, match="could not be read"):
        lab.ai.search("hello")


# -- facts: the part that has to be right ------------------------------------


def test_the_best_run_is_chosen_by_code(lab: Any, fake: FakeOllama, runs: dict[str, str]) -> None:
    fake.answer = "The best run is lr-0.01."  # wrong on purpose
    facts = lab.ai.explain([runs["lr-0.01"], runs["lr-0.5"], runs["lr-0.1"]]).facts
    assert "Runs are ranked by test_loss, where lower is better." in facts
    assert "Best run: lr-0.5." in facts
    assert "Worst run: lr-0.01." in facts
    assert "In these runs, a larger lr always gave a better test_loss." in facts
    assert "Best run: lr-0.5." in fake.requests[0]["prompt"]


def _run(name: str, metrics: dict[str, float], **params: str) -> Run:
    return Run(name * 32, 1, name, FINISHED, "2024-01-01", None, params=params, metrics=metrics)


def test_no_winner_is_named_when_the_metric_is_unclear() -> None:
    runs = [_run("a", {"widgets": 1}), _run("b", {"widgets": 2})]
    assert not any("Best run" in fact for fact in assistant.comparison_facts(runs))
    chosen = assistant.comparison_facts(runs, "widgets", higher_is_better=True)
    assert "Best run: b." in chosen
    unrelated = [_run("a", {"x": 1}), _run("b", {"y": 2})]
    assert any("cannot be ranked" in fact for fact in assistant.comparison_facts(unrelated))
    with pytest.raises(InvalidInputError, match="metric named 'z'"):
        assistant.comparison_facts(unrelated, "z")


def test_a_trend_is_only_claimed_when_it_holds() -> None:
    mixed = [
        _run("a", {"accuracy": 0.9}, depth="5"),
        _run("b", {"accuracy": 0.8}, depth="1"),
        _run("c", {"accuracy": 0.7}, depth="9"),
    ]
    assert any("does not simply rise or fall" in f for f in assistant.comparison_facts(mixed))
    assert not any("In these runs" in f for f in assistant.comparison_facts(mixed[:2]))


def test_a_metric_that_got_worse_at_the_end_is_reported(lab: Any, workspace: Workspace) -> None:
    with lab.start_run() as run:
        for step, value in enumerate([0.6, 0.85, 0.7]):
            lab.log_metric("val_accuracy", value, step=step)
    stored = workspace.tracking.get_run(run.id)
    assert stored is not None
    (fact,) = [f for f in assistant.run_facts(workspace, stored) if "went from" in f]
    assert "best at step 1 (0.85) and got worse after that" in fact


# -- failures ----------------------------------------------------------------


def test_the_error_of_a_failed_run_is_saved_and_explained(
    lab: Any, fake: FakeOllama, runs: dict[str, str]
) -> None:
    facts = lab.ai.explain(runs["broken"]).facts
    assert "Error: ValueError: could not convert string to float: 'unknown'" in facts
    assert any("test_ai.py" in fact for fact in facts)
    assert "Traceback" in fake.requests[0]["prompt"]


def test_a_pipeline_failure_points_at_the_step(
    lab: Any, fake: FakeOllama, workspace: Workspace
) -> None:
    @lab.step
    def clean() -> float:
        return 1 / 0

    @lab.pipeline(name="nightly")
    def nightly() -> float:
        return clean()

    with pytest.raises(ZeroDivisionError):
        nightly.run()
    with pytest.raises(TypeError):
        nightly.run(wrong=1)  # breaks before any step starts
    bad_call, bad_step = [r for r in workspace.tracking.list_runs() if r.name == "nightly"]
    assert "The part that broke is 'clean'." in lab.ai.explain(bad_step.id).facts
    assert any("TypeError" in fact for fact in lab.ai.explain(bad_call.id).facts)


def test_old_failures_without_a_saved_error_say_so(
    lab: Any, fake: FakeOllama, workspace: Workspace
) -> None:
    lab.start_run(name="old")
    lab.end_run(failed=True)
    (run,) = workspace.tracking.list_runs()
    with pytest.raises(InvalidInputError, match="No error was saved"):
        lab.ai.explain(run.id)


# -- drift and drafts --------------------------------------------------------


@pytest.fixture
def drifted(lab: Any, tmp_path: Path) -> None:
    for name, shift in (("train", 0), ("march", 500)):
        path = tmp_path / f"{name}.csv"
        path.write_text("age,pay\n" + "".join(f"{i + shift},{i}\n" for i in range(100)))
        lab.log_dataset(path)


def test_drift_facts_name_the_column_that_moved(lab: Any, fake: FakeOllama, drifted: None) -> None:
    facts = lab.ai.explain_drift("train", "march").facts
    assert "Columns that moved past the alert level: age." in facts
    assert "age: a large shift; its average went from 49.5 to 549.5." in facts


def test_drafts_are_not_saved(
    lab: Any, fake: FakeOllama, runs: dict[str, str], workspace: Workspace
) -> None:
    with lab.start_run() as run:
        uri = lab.log_model({"w": 1})
    lab.register_model(uri, "house")
    assert lab.ai.draft_notes(run.id).text == "It went well."
    assert lab.ai.draft_description("house").text == "It went well."
    assert workspace.tracking.get_run(run.id).notes == ""  # type: ignore[union-attr]
    assert workspace.registry.get_model("house").description == ""  # type: ignore[union-attr]


# -- web pages ---------------------------------------------------------------


@pytest.fixture
def client(workspace: Workspace) -> Iterator[TestClient]:
    with TestClient(create_app(workspace), base_url="http://localhost") as c:
        yield c


def test_pages_hide_ai_when_there_is_no_model(client: TestClient, runs: dict[str, str]) -> None:
    page = client.get(f"/runs/{runs['lr-0.1']}").text
    assert "Explain this run" not in page
    assert "Ask in plain English" not in client.get("/experiments/1").text
    refused = client.post(f"/runs/{runs['lr-0.1']}/explain")
    assert refused.status_code == 503
    assert "turned off" in refused.text
    # The saved error is useful without a model.
    assert "could not convert string to float" in client.get(f"/runs/{runs['broken']}").text


def test_asking_shows_the_filter_it_used(
    client: TestClient, fake: FakeOllama, runs: dict[str, str]
) -> None:
    fake.will_search(("params.lr", ">=", "0.1"))
    assert "Ask in plain English" in client.get("/experiments/1").text
    page = client.post("/experiments/1/ask", data={"question": "<b>big</b> steps"})
    assert page.url.params["q"] == "params.lr >= 0.1"
    assert "Check that this is what you meant" in page.text
    assert "<b>big</b>" not in page.text
    assert client.post("/experiments/99/ask", data={"question": "x"}).status_code == 404


def test_explanations_are_labelled_and_escaped(
    client: TestClient, fake: FakeOllama, runs: dict[str, str]
) -> None:
    fake.answer = "Good <script>alert(1)</script>"
    several = [runs["lr-0.1"], runs["lr-0.5"]]
    assert "Explain the differences" in client.get("/compare", params={"run": several}).text
    pages = [
        client.post(f"/runs/{runs['lr-0.1']}/explain"),
        client.post(f"/runs/{runs['broken']}/explain"),
        client.post("/compare/explain", data={"run": several, "metric": "train_loss"}),
    ]
    for page in pages:
        assert page.status_code == 200
        assert "AI-generated, may be wrong" in page.text
        assert "<script>alert" not in page.text
    assert "Runs are ranked by train_loss" in pages[2].text


def test_drift_can_be_explained_on_the_page(
    client: TestClient, fake: FakeOllama, drifted: None
) -> None:
    choice = {"reference": "train", "current": "march"}
    assert "Explain this drift" in client.get("/monitoring", params=choice).text
    assert "It went well." in client.post("/monitoring/explain", data=choice).text


def test_drafts_wait_in_the_form_until_saved(
    client: TestClient, fake: FakeOllama, lab: Any, workspace: Workspace
) -> None:
    with lab.start_run() as run:
        lab.set_notes("mine")
        uri = lab.log_model({"w": 1})
    lab.register_model(uri, "house")
    page = client.post(f"/runs/{run.id}/draft-notes").text
    assert "mine\n\nIt went well." in page
    assert workspace.tracking.get_run(run.id).notes == "mine"  # type: ignore[union-attr]

    assert "It went well." in client.post("/models/house/draft-description").text
    client.post("/models/house/description", data={"description": "Prices"})
    assert workspace.registry.get_model("house").description == "Prices"  # type: ignore[union-attr]
    assert client.post("/models/nope/description", data={"description": "x"}).status_code == 404


# -- command line ------------------------------------------------------------


def test_ask_and_explain_commands(
    fake: FakeOllama,
    runs: dict[str, str],
    workspace: Workspace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = ["--home", str(workspace.home)]
    fake.will_search(("params.lr", "=", "0.5"))
    assert cli.main([*home, "ask", "the big one"]) == 0
    out = capsys.readouterr().out
    assert "Filter: params.lr = 0.5" in out and "lr-0.5" in out

    fake.answer = "Bigger steps helped."
    short = [runs["lr-0.1"][:8], runs["lr-0.5"][:8]]
    assert cli.main([*home, "explain", *short, "--metric", "test_loss", "--higher-is-better"]) == 0
    out = capsys.readouterr().out
    assert "Best run: lr-0.1." in out  # the direction the user gave wins over the guess
    assert "may be wrong" in out and "Bigger steps helped." in out

    assert cli.main([*home, "explain", "zzz"]) == 2
    assert "No run has an id" in capsys.readouterr().err


def test_commands_explain_that_ollama_is_missing(
    workspace: Workspace, runs: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--home", str(workspace.home), "ask", "failed runs"]) == 2
    assert "turned off" in capsys.readouterr().err
