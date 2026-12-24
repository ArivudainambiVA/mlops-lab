"""LLM helpers: a versioned prompt registry, traces of calls, and simple evaluation.

Nothing here calls a model. You pass in the function that does, so the same code works with
a hosted API or a local model.
"""

from __future__ import annotations

import re
import string
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from mlops_lab import audit
from mlops_lab.db import utc_now
from mlops_lab.errors import InvalidInputError, NotFoundError
from mlops_lab.workspace import Workspace

_NAME = re.compile(r"^[\w.-]{1,64}$")


def register_prompt(workspace: Workspace, name: str, template: str) -> int:
    """Store a new version of a prompt template. Placeholders look like ``{question}``."""
    if not _NAME.match(name):
        raise InvalidInputError("Prompt name must be 1-64 letters, digits, '.', '_' or '-'.")
    if not template.strip():
        raise InvalidInputError("Prompt template must not be empty.")
    with workspace.db.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        version = conn.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM prompts WHERE name = ?", (name,)
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO prompts (name, version, template, created_at) VALUES (?, ?, ?, ?)",
            (name, version, template, utc_now()),
        )
        audit.record(conn, "register_prompt", f"{name} v{version}")
    return int(version)


def get_prompt(workspace: Workspace, name: str, version: int | None = None) -> dict[str, Any]:
    """The given version of a prompt, or the newest one."""
    with workspace.db.connect() as conn:
        if version is None:
            row = conn.execute(
                "SELECT * FROM prompts WHERE name = ? ORDER BY version DESC LIMIT 1", (name,)
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM prompts WHERE name = ? AND version = ?", (name, version)
            ).fetchone()
    if row is None:
        raise NotFoundError(f"No prompt {name!r}" + ("" if version is None else f" v{version}."))
    return dict(row)


def list_prompts(workspace: Workspace) -> list[dict[str, Any]]:
    with workspace.db.connect() as conn:
        rows = conn.execute(
            "SELECT name, MAX(version) AS latest, COUNT(*) AS versions FROM prompts"
            " GROUP BY name ORDER BY name"
        ).fetchall()
    return [dict(r) for r in rows]


def render_prompt(template: str, **variables: object) -> str:
    """Fill in ``{placeholders}``. A missing value is reported by name."""
    try:
        return template.format(**variables)
    except KeyError as exc:
        raise InvalidInputError(f"The prompt needs a value for {exc.args[0]!r}.") from exc
    except (IndexError, ValueError) as exc:
        raise InvalidInputError(
            "Placeholders need a name, like {question}. Write {{ and }} for plain braces."
        ) from exc


def placeholders(template: str) -> list[str]:
    return sorted({f for _, f, _, _ in string.Formatter().parse(template) if f})


def record_trace(
    workspace: Workspace,
    name: str,
    prompt: str,
    response: str,
    latency_ms: float,
    run_id: str | None = None,
) -> int:
    with workspace.db.connect() as conn:
        cursor = conn.execute(
            "INSERT INTO traces (run_id, name, prompt, response, latency_ms, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, name, prompt, response, float(latency_ms), utc_now()),
        )
        return int(cursor.lastrowid or 0)


def list_traces(
    workspace: Workspace, name: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    where, args = ("WHERE name = ?", [name]) if name else ("", [])
    with workspace.db.connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM traces {where} ORDER BY id DESC LIMIT ?", [*args, limit]
        ).fetchall()
    return [dict(r) for r in rows]


def exact_match(expected: str, actual: str) -> bool:
    return expected.strip().lower() == actual.strip().lower()


@dataclass(frozen=True)
class EvalResult:
    score: float
    cases: int
    failures: list[dict[str, str]] = field(default_factory=list)


def evaluate(
    cases: Sequence[Mapping[str, str]],
    predict: Callable[[str], str],
    scorer: Callable[[str, str], bool] = exact_match,
) -> EvalResult:
    """Run ``predict`` on each case's ``input`` and score it against ``expected``."""
    if not cases:
        raise InvalidInputError("Evaluation needs at least one case.")
    failures = []
    for case in cases:
        actual = str(predict(case["input"]))
        if not scorer(case["expected"], actual):
            failures.append(
                {"input": case["input"], "expected": case["expected"], "actual": actual}
            )
    score = (len(cases) - len(failures)) / len(cases)
    return EvalResult(round(score, 4), len(cases), failures)
