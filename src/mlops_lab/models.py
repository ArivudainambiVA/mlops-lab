"""Plain data objects shared by the store, the SDK and the UI."""

from __future__ import annotations

from dataclasses import dataclass, field

RUNNING = "RUNNING"
FINISHED = "FINISHED"
FAILED = "FAILED"


@dataclass(frozen=True)
class Experiment:
    id: int
    name: str
    created_at: str
    run_count: int = 0
    tags: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Run:
    id: str
    experiment_id: int
    name: str
    status: str
    start_time: str
    end_time: str | None
    notes: str = ""
    params: dict[str, str] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    # Latest value of every metric (the value logged at the highest step).
    metrics: dict[str, float] = field(default_factory=dict)
    # The run this one belongs to: a sweep trial or a pipeline step belongs to its parent run.
    parent_run_id: str | None = None


@dataclass(frozen=True)
class MetricPoint:
    step: int
    value: float
    timestamp: str


@dataclass(frozen=True)
class ModelVersion:
    model_name: str
    version: int
    source: str  # a ``runs:/<run_id>/<name>`` URI
    run_id: str
    created_at: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class RegisteredModel:
    name: str
    description: str
    created_at: str
    versions: tuple[ModelVersion, ...] = ()

    @property
    def latest(self) -> ModelVersion | None:
        return self.versions[0] if self.versions else None
