"""Schedule a pipeline with the operating system's own scheduler.

mlops-lab does not keep a background process alive. It prints the command that tells Windows
Task Scheduler (or cron on macOS and Linux) to run the pipeline every day at a given time.
"""

from __future__ import annotations

import re
import shlex
import sys

from mlops_lab.errors import InvalidInputError

_TARGET = re.compile(r"^[\w.]+:\w+$")
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def schedule_command(
    target: str,
    at: str,
    platform: str | None = None,
    home: str | None = None,
    folder: str | None = None,
) -> str:
    """The command that runs ``target`` (``module:function``) daily at ``at`` (``HH:MM``).

    Schedulers start jobs in their own folder with their own environment, so pass the workspace
    (``home``) and the project ``folder`` that holds the pipeline module.
    """
    if not _TARGET.match(target):
        raise InvalidInputError("Pipeline must look like 'package.module:function'.")
    if not _TIME.match(at):
        raise InvalidInputError("Time must look like 'HH:MM' (24-hour clock).")
    windows = (platform or sys.platform).startswith("win")

    def quote(path: str) -> str:
        return f'\\"{path}\\"' if windows else shlex.quote(path)

    run = "-m mlops_lab"
    if home:
        run += f" --home {quote(home)}"
    run += f" run-pipeline {target}"
    if folder:
        run += f" --dir {quote(folder)}"
    name = re.sub(r"[^\w]+", "-", target).strip("-")
    if windows:
        return (
            f'schtasks /Create /SC DAILY /ST {at} /TN "mlops-lab-{name}"'
            f' /TR "{quote(sys.executable)} {run}"'
        )
    hour, minute = at.split(":")
    return f"{int(minute)} {int(hour)} * * * {quote(sys.executable)} {run}"
