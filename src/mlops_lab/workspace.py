"""A workspace is a folder holding the database and artifacts, plus the stores on top."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from mlops_lab.db import Database
from mlops_lab.registry import ModelRegistry
from mlops_lab.tracking import TrackingStore

HOME_ENV_VAR = "MLOPS_LAB_HOME"
DB_FILE = "mlops-lab.db"
ARTIFACTS_DIR = "artifacts"


def default_home() -> Path:
    return Path(os.environ.get(HOME_ENV_VAR) or Path.home() / ".mlops-lab")


class Workspace:
    def __init__(self, home: str | Path | None = None) -> None:
        self.home = Path(home or default_home()).expanduser().resolve()
        self.db = Database(self.home / DB_FILE)
        self.tracking = TrackingStore(self.db, self.home / ARTIFACTS_DIR)
        self.registry = ModelRegistry(self.db, self.tracking)

    def reset(self) -> None:
        """Delete all runs, models and artifacts. Other files in the folder are untouched."""
        self.db.clear()
        shutil.rmtree(self.tracking.artifact_root, ignore_errors=True)

    def close(self) -> None:
        self.db.close()
