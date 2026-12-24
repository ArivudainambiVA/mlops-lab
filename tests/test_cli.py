from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from mlops_lab import cli
from mlops_lab.workspace import Workspace


def _run_count(home: Path) -> int:
    workspace = Workspace(home)
    try:
        return workspace.tracking.count_runs()
    finally:
        workspace.close()


@pytest.fixture(autouse=True)
def _restore_sdk(lab: Any) -> None:
    """The demo command changes the SDK's workspace; the `lab` fixture restores it."""


def test_demo_then_reset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = tmp_path / "home"
    assert cli.main(["--home", str(home), "demo"]) == 0
    assert "Logged 4 demo runs" in capsys.readouterr().out
    assert _run_count(home) == 4

    # Without --yes nothing is deleted.
    assert cli.main(["--home", str(home), "reset"]) == 1
    assert _run_count(home) == 4

    assert cli.main(["--home", str(home), "reset", "--yes"]) == 0
    assert _run_count(home) == 0
    assert not (home / "artifacts").exists()


def test_reset_removes_datasets_and_cached_steps(tmp_path: Path) -> None:
    home = tmp_path / "home"
    for folder in ("datasets", "cache"):
        (home / folder).mkdir(parents=True)
        (home / folder / "old").write_text("private")
    cli.main(["--home", str(home), "reset", "--yes"])
    assert not (home / "datasets").exists()
    assert not (home / "cache").exists()


def test_reset_leaves_unrelated_files_alone(tmp_path: Path) -> None:
    home = tmp_path / "other"
    home.mkdir()
    keep = home / "notes.txt"
    keep.write_text("mine")
    cli.main(["--home", str(home), "reset", "--yes"])
    assert keep.read_text() == "mine"


def test_up_serves_on_loopback_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append(kwargs))

    assert cli.main(["--home", str(tmp_path), "up", "--no-browser", "--port", "9123"]) == 0
    assert calls == [{"host": "127.0.0.1", "port": 9123, "log_level": "warning"}]
    assert "Warning" not in capsys.readouterr().out


def test_up_warns_when_listening_on_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: None)
    cli.main(["--home", str(tmp_path), "up", "--no-browser", "--host", "0.0.0.0"])
    assert "no authentication" in capsys.readouterr().out


def test_a_command_is_required() -> None:
    with pytest.raises(SystemExit):
        cli.main([])


def test_search_prints_a_table_or_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = str(tmp_path / "home")
    cli.main(["--home", home, "demo"])
    capsys.readouterr()

    assert cli.main(["--home", home, "search", "params.learning_rate >= 0.1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2  # learning rates 0.1 and 0.5
    assert all("train_loss=" in line for line in lines)

    assert cli.main(["--home", home, "search", "--json", "--limit", "1"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data) == 1
    assert data[0]["params"]["learning_rate"] in {"0.01", "0.05", "0.1", "0.5"}


def test_search_reports_mistakes_with_exit_code_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = str(tmp_path / "home")
    assert cli.main(["--home", home, "search", "loss < 1"]) == 2
    assert "Cannot read" in capsys.readouterr().err
    assert cli.main(["--home", home, "search", "--experiment", "missing"]) == 2
    assert "No experiment named 'missing'" in capsys.readouterr().err


def test_empty_search_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--home", str(tmp_path / "empty"), "search"]) == 0
    assert capsys.readouterr().out.strip() == "No runs match."


def test_predict_scores_a_csv_with_a_logged_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from doubler import Doubler

    import mlops_lab

    home = str(tmp_path / "home")
    mlops_lab.set_workspace(home)
    with mlops_lab.start_run():
        uri = mlops_lab.log_model(Doubler())
    mlops_lab.close()
    run_uri = f"runs:/{uri.split('/')[1]}/model"

    source = tmp_path / "in.csv"
    source.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    target = tmp_path / "out.csv"
    assert (
        cli.main(
            ["--home", home, "predict", run_uri, "--input", str(source), "--output", str(target)]
        )
        == 0
    )
    assert target.read_text().splitlines() == ["a,b,prediction", "1,2,6", "3,4,14"]


def test_serve_starts_uvicorn_and_reports_missing_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append(kwargs))
    home = str(tmp_path / "home")
    assert cli.main(["--home", home, "serve", "models:/missing@production"]) == 2
    assert "No registered model" in capsys.readouterr().err
    assert calls == []


@pytest.mark.parametrize(
    "command",
    [
        ["predict", "models:/m/1", "--input", "missing.csv"],
        ["import", "missing.zip"],
        ["import", __file__],
        ["run-pipeline", "no_such_module:train"],
        ["run-pipeline", "pipeline_example:demo_pipeline", "--dir", "no-such-folder"],
    ],
)
def test_wrong_paths_are_explained_without_a_traceback(
    command: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--home", str(tmp_path / "home"), *command]) == 2
    assert capsys.readouterr().err.startswith("Error: ")


def test_schedule_prints_the_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["schedule", "pkg:train", "--at", "06:15"]) == 0
    assert "run-pipeline pkg:train" in capsys.readouterr().out


def test_schedule_remembers_the_workspace_and_project_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--home", "home", "schedule", "pkg:train"]) == 0
    command = capsys.readouterr().out
    assert str(tmp_path.resolve() / "home") in command
    assert "--dir" in command and str(tmp_path.resolve()) in command.split("--dir")[1]


def test_run_pipeline_runs_a_decorated_pipeline(tmp_path: Path) -> None:
    from mlops_lab.workspace import Workspace

    home = str(tmp_path / "home")
    assert (
        cli.main(
            ["--home", home, "run-pipeline", "pipeline_example:demo_pipeline", "--param", "x=5"]
        )
        == 0
    )
    workspace = Workspace(home)
    try:
        (parent,) = [r for r in workspace.tracking.list_runs() if r.name == "cli-demo"]
        assert parent.params == {"x": "5"}
    finally:
        workspace.close()


def test_run_pipeline_refuses_plain_functions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = str(tmp_path / "home")
    assert cli.main(["--home", home, "run-pipeline", "pipeline_example:double"]) == 2
    assert "@pipeline" in capsys.readouterr().err


def test_export_and_import_commands(tmp_path: Path) -> None:
    home = str(tmp_path / "home")
    cli.main(["--home", home, "demo"])
    archive = str(tmp_path / "backup.zip")
    assert cli.main(["--home", home, "export", archive]) == 0
    assert cli.main(["--home", str(tmp_path / "restored"), "import", archive]) == 0
    assert cli.main(["--home", str(tmp_path / "restored"), "import", archive]) == 2
