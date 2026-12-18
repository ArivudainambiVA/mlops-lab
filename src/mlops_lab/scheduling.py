"""Schedule a pipeline with the operating system's own scheduler.

mlops-lab does not keep a background process alive. It prints the command that tells Windows
Task Scheduler (or cron on macOS and Linux) to run the pipeline every day at a given time.
"""

from __future__ import annotations

import re
import sys

from mlops_lab.errors import InvalidInputError

_TARGET = re.compile(r"^[\w.]+:\w+$")
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def schedule_command(target: str, at: str, platform: str | None = None) -> str:
    """The command that runs ``target`` (``module:function``) daily at ``at`` (``HH:MM``)."""
    if not _TARGET.match(target):
        raise InvalidInputError("Pipeline must look like 'package.module:function'.")
    if not _TIME.match(at):
        raise InvalidInputError("Time must look like 'HH:MM' (24-hour clock).")
    python = sys.executable
    run = f"-m mlops_lab run-pipeline {target}"
    name = re.sub(r"[^\w]+", "-", target).strip("-")
    if (platform or sys.platform).startswith("win"):
        return (
            f'schtasks /Create /SC DAILY /ST {at} /TN "mlops-lab-{name}" /TR "\\"{python}\\" {run}"'
        )
    hour, minute = at.split(":")
    return f"{int(minute)} {int(hour)} * * * {python} {run}"
