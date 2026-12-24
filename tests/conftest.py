from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import mlops_lab
import mlops_lab.sdk as sdk
from mlops_lab.workspace import Workspace


@pytest.fixture(autouse=True)
def _no_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never use an Ollama that happens to run on this machine (see test_ai.py for a fake one)."""
    monkeypatch.setenv("MLOPS_LAB_AI_URL", "off")


@pytest.fixture
def workspace(tmp_path: Path) -> Iterator[Workspace]:
    ws = Workspace(tmp_path / "home")
    yield ws
    ws.close()


@pytest.fixture
def lab(workspace: Workspace) -> Iterator[Any]:
    """The public API (the mlops_lab package), pointed at a throw-away workspace."""
    sdk.set_workspace(workspace.home)
    yield mlops_lab
    mlops_lab.close()
