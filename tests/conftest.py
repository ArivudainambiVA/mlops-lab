from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import mlops_lab
import mlops_lab.sdk as sdk
from mlops_lab.workspace import Workspace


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
