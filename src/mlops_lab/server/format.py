"""Template filters that turn stored values into readable text."""

from __future__ import annotations

from datetime import datetime

from mlops_lab.models import Run


def when(iso: str | None) -> str:
    """UTC ISO timestamp -> local ``YYYY-MM-DD HH:MM``."""
    if not iso:
        return "-"
    return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M")


def duration(run: Run) -> str:
    if run.end_time is None:
        return "-"
    seconds = int(
        (
            datetime.fromisoformat(run.end_time) - datetime.fromisoformat(run.start_time)
        ).total_seconds()
    )
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def number(value: float) -> str:
    return f"{value:.4g}"
