"""What a run was run with: Python, platform, code version, command line and packages."""

from __future__ import annotations

import platform
import subprocess
import sys
from importlib import metadata

import mlops_lab

REQUIREMENTS_FILE = "environment/requirements.txt"


def environment_tags() -> dict[str, str]:
    """Tags describing the machine and code. Keys start with ``env.`` to be easy to find."""
    tags = {
        "env.python": platform.python_version(),
        "env.platform": platform.platform(),
        "env.mlops_lab": mlops_lab.__version__,
        "env.command": " ".join(sys.argv),
    }
    commit = _git_commit()
    if commit is not None:
        tags["env.git_commit"] = commit
    return tags


def installed_packages() -> list[str]:
    """``name==version`` for every installed package, in the same format as requirements.txt."""
    pins = set()
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            pins.add(f"{name}=={dist.version}")
    return sorted(pins, key=str.lower)


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):  # git is not installed or hangs
        return None
    return result.stdout.strip() if result.returncode == 0 else None
