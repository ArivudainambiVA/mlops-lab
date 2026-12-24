from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import pytest

from mlops_lab.errors import InvalidInputError
from mlops_lab.export import export_workspace, import_workspace
from mlops_lab.workspace import Workspace


def test_export_then_import_restores_runs_and_artifacts(
    lab: Any, workspace: Workspace, tmp_path: Path
) -> None:
    with lab.start_run(name="kept") as run:
        lab.log_metric("loss", 0.2)
        lab.log_text("hello", "notes/hi.txt")
    archive = tmp_path / "workspace.zip"
    assert export_workspace(workspace, archive) > 2

    home = tmp_path / "copy"
    assert import_workspace(archive, home) > 0
    restored = Workspace(home)
    try:
        copied = restored.tracking.get_run(run.id)
        assert copied is not None
        assert copied.name == "kept"
        assert copied.metrics == {"loss": 0.2}
        assert restored.tracking.artifact_path(run.id, "notes/hi.txt").read_text() == "hello"
    finally:
        restored.close()


def test_import_refuses_to_replace_data_without_force(workspace: Workspace, tmp_path: Path) -> None:
    archive = tmp_path / "workspace.zip"
    export_workspace(workspace, archive)
    with pytest.raises(InvalidInputError, match="--force"):
        import_workspace(archive, workspace.home)
    workspace.close()  # Windows will not replace a database file that is open
    assert import_workspace(archive, workspace.home, force=True) > 0


def test_archives_cannot_write_outside_the_workspace(tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("manifest.json", "{}")
        zf.writestr("../escaped.txt", "nope")
    home = tmp_path / "home"
    home.mkdir()
    with pytest.raises(InvalidInputError, match="outside the workspace"):
        import_workspace(archive, home)
    assert not (tmp_path / "escaped.txt").exists()


def test_only_mlops_lab_exports_are_accepted(tmp_path: Path) -> None:
    archive = tmp_path / "other.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("readme.txt", "hi")
    with pytest.raises(InvalidInputError, match="manifest"):
        import_workspace(archive, tmp_path / "home")


def test_forced_import_replaces_old_files_but_only_for_a_sound_archive(
    workspace: Workspace, tmp_path: Path
) -> None:
    archive = tmp_path / "workspace.zip"
    export_workspace(workspace, archive)
    home = tmp_path / "copy"
    import_workspace(archive, home)
    old = home / "datasets" / "old.csv"
    old.parent.mkdir()
    old.write_text("a")

    damaged = tmp_path / "damaged.zip"
    with zipfile.ZipFile(damaged, "w") as zf:
        zf.writestr("manifest.json", "{}")
        zf.writestr("mlops-lab.db", "ORIGINAL")
    damaged.write_bytes(damaged.read_bytes().replace(b"ORIGINAL", b"FLIPPED!"))
    with pytest.raises(InvalidInputError, match="damaged"):
        import_workspace(damaged, home, force=True)
    assert old.exists()

    import_workspace(archive, home, force=True)
    assert not old.exists()
