"""The guided path, run the way a user runs it: real commands, real servers, real HTTP."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import sysconfig
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(sysconfig.get_path("scripts")) / (
    "mlops-lab.exe" if sys.platform == "win32" else "mlops-lab"
)
Cli = Callable[..., str]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    return folder


@pytest.fixture
def cli(project: Path) -> Cli:
    """Run the installed ``mlops-lab`` script from the project folder and return its output."""

    def run(*args: str, code: int = 0, cwd: Path = project) -> str:
        done = subprocess.run(
            [str(SCRIPT), "--home", str(project / "home"), *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == code, done.stderr
        return done.stdout + done.stderr

    return run


@contextmanager
def _server(project: Path, *args: str) -> Iterator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(SCRIPT), "--home", str(project / "home"), *args, "--port", str(port)]
    process = subprocess.Popen(command, cwd=project, stdout=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert process.poll() is None, "the server stopped"
                time.sleep(0.25)
        yield f"http://127.0.0.1:{port}"
    finally:
        process.kill()
        process.wait()


def _get(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=20) as response:
        return json.load(response)


def _post(url: str, body: bytes, kind: str) -> bytes:
    request = urllib.request.Request(url, body, {"Content-Type": kind})
    with urllib.request.urlopen(request, timeout=20) as response:
        return bytes(response.read())


def _form(url: str, **fields: object) -> None:
    _post(url, urllib.parse.urlencode(fields).encode(), "application/x-www-form-urlencoded")


def test_demo_to_served_and_monitored_model(cli: Cli, project: Path) -> None:
    cli("demo")
    best = json.loads(cli("search", "--json", "--order-by", "metrics.test_mse"))[0]["id"]
    with _server(project, "up", "--no-browser") as ui:
        _form(f"{ui}/runs/{best}/register", name="house", model="model")
        _form(f"{ui}/models/house/aliases", alias="production", version=1)
        with _server(project, "serve", "models:/house@production") as api:
            for inputs in ([0.5], [[0.5]]):
                body = json.dumps({"inputs": inputs}).encode()
                answer = json.loads(_post(f"{api}/invocations", body, "application/json"))
                assert answer["predictions"] == [pytest.approx(3.5, abs=0.3)]
        lineage = _get(f"{ui}/api/models/house/versions/1/lineage")
        assert lineage["predictions_served"] == 2

    (project / "in.csv").write_text("x\n0.5\n", encoding="utf-8")
    assert "x,prediction" in cli("predict", "models:/house@production", "--input", "in.csv")


def test_commands_find_code_in_the_project_folder(cli: Cli, project: Path) -> None:
    (project / "work.py").write_text(
        "import mlops_lab as lab\n"
        "class Total:\n"
        "    def predict(self, rows): return [sum(row) for row in rows]\n"
        "@lab.pipeline\n"
        "def train(): return lab.log_model(Total())\n",
        encoding="utf-8",
    )
    cli("run-pipeline", "work:train")
    run_id = json.loads(cli("search", "--json"))[0]["id"]
    (project / "in.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    assert "1,2,3" in cli("predict", f"runs:/{run_id}/model", "--input", "in.csv")

    # The class is out of reach from another folder: explain it instead of a traceback.
    source = str(project / "in.csv")
    message = cli("predict", f"runs:/{run_id}/model", "--input", source, code=2, cwd=project.parent)
    assert "folder that holds the module" in message
