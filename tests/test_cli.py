from __future__ import annotations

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
