"""AI help: search in plain English, and explanations of runs, failures and drift.

A small local model writes well but reasons badly, so the work is split. This module works out
the facts (which run is best, what changed) in plain Python, and the model only puts them into
words. Search goes the other way: the model proposes a filter, and the code checks it. Nothing
here changes the workspace.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from mlops_lab import monitoring, ollama
from mlops_lab.errors import AIError, InvalidInputError, NotFoundError
from mlops_lab.models import FAILED, FINISHED, RUNNING, Run
from mlops_lab.search import parse_filter
from mlops_lab.tracking import ERROR_FILE
from mlops_lab.workspace import Workspace

MAX_COMPARED = 20
_MAX_FIELDS = 80
_MAX_FACTS = 12_000  # characters; the rest would not fit in the model's memory
_MAX_ERROR = 3_000
_OPERATORS = ["=", "!=", "<", "<=", ">", ">="]
_TEXT_OPERATORS = ["=", "!="]
_STATUSES = [FINISHED, FAILED, RUNNING]
_SEARCHABLE = re.compile(r"^[\w.\-]+$")
_FRAME = re.compile(r'^\s*File "(?P<file>.+)", line (?P<line>\d+), in (?P<where>.+)$', re.M)
_LOWER_IS_BETTER = frozenset(
    {
        "loss",
        "error",
        "err",
        "mse",
        "rmse",
        "mae",
        "mape",
        "logloss",
        "perplexity",
        "latency",
        "wer",
        "cer",
    }
)
_HIGHER_IS_BETTER = frozenset(
    {
        "accuracy",
        "acc",
        "auc",
        "f1",
        "precision",
        "recall",
        "r2",
        "score",
        "bleu",
        "rouge",
        "iou",
        "dice",
    }
)
_HELD_OUT = frozenset(("test", "val", "valid", "validation", "eval"))

_STYLE = (
    "Write for a beginner in machine learning, in plain English without markdown, headings or"
    " lists. Use only the facts below. Do not add numbers that are not in the facts, and do not"
    " recommend settings to try."
)


@dataclass(frozen=True)
class SearchAnswer:
    question: str
    filter: str
    runs: list[Run]
    model: str


@dataclass(frozen=True)
class Explanation:
    """``facts`` were calculated by mlops-lab; ``text`` was written by ``model``, from them."""

    facts: list[str]
    text: str
    model: str


# -- search in plain English -------------------------------------------------


def search(
    workspace: Workspace, question: str, experiment: str | None = None, limit: int | None = 100
) -> SearchAnswer:
    """Turn a question into a search filter and run it. The filter is returned to be checked."""
    filter_string, model = to_filter(workspace, question, experiment)
    runs = workspace.tracking.search_runs(filter_string, experiment, limit=limit)
    return SearchAnswer(question, filter_string, runs, model)


def to_filter(
    workspace: Workspace, question: str, experiment: str | None = None
) -> tuple[str, str]:
    """Return ``(filter, model name)`` for a question such as "runs with loss below 0.5"."""
    if not question.strip():
        raise InvalidInputError("Ask a question, e.g. runs with loss below 0.5.")
    numbers, texts = _fields(workspace.tracking.search_runs(experiment=experiment, limit=None))

    # The shape of the answer rules out most mistakes: the model may only choose fields that
    # exist, compare text with = or !=, and has no way to write "or".
    def condition(fields: list[str], ops: list[str], value: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "field": {"type": "string", "enum": fields},
                "op": {"type": "string", "enum": ops},
                "value": value,
            },
            "required": ["field", "op", "value"],
        }

    kinds = [
        condition(["attributes.status"], _TEXT_OPERATORS, {"type": "string", "enum": _STATUSES}),
        condition(texts, _TEXT_OPERATORS, {"type": "string"}),
    ]
    if numbers:
        kinds.append(condition(numbers, _OPERATORS, {"type": "number"}))
    schema = {
        "type": "object",
        "properties": {"conditions": {"type": "array", "items": {"anyOf": kinds}}},
        "required": ["conditions"],
    }
    answer, model = ollama.generate(
        "Turn the question about machine learning runs into conditions that must all be true.\n"
        "Use one condition for each thing the question asks for, and nothing more.\n"
        "If the question does not describe runs to look for, return no conditions.\n"
        f"Number fields: {', '.join(numbers) or 'none'}\n"
        f"Text fields: {', '.join(texts)}\n"
        "attributes.status is FINISHED, FAILED (it crashed or had an error) or RUNNING.\n"
        "Words for numbers: over, above, more than: >. At least: >=. Under, below, less than: <."
        " At most: <=. With, of, or just the number: =.\n"
        'Example: "failed runs" -> {"conditions": [{"field": "attributes.status", "op": "=",'
        ' "value": "FAILED"}]}\n'
        f"Question: {question.strip()[:500]}",
        schema,
    )
    return _checked_filter(answer, numbers, texts), model


def _fields(runs: Sequence[Run]) -> tuple[list[str], list[str]]:
    """The names that can be searched: those that hold numbers, and those that hold text."""
    used: Counter[str] = Counter()
    worded = set()
    for run in runs:
        used.update(f"metrics.{key}" for key in run.metrics if _SEARCHABLE.match(key))
        for scope, values in (("params", run.params), ("tags", run.tags)):
            for key, value in values.items():
                if _SEARCHABLE.match(key):
                    used[f"{scope}.{key}"] += 1
                    if not _is_number(value):
                        worded.add(f"{scope}.{key}")
    common = sorted(name for name, _ in used.most_common(_MAX_FIELDS))
    numbers = [name for name in common if name not in worded]
    return numbers, ["attributes.name", *(name for name in common if name in worded)]


def _checked_filter(answer: str, numbers: Sequence[str], texts: Sequence[str]) -> str:
    """Build the filter from the model's conditions, refusing anything that makes no sense.
    Not every Ollama version enforces the requested shape, so nothing is taken on trust."""
    try:
        conditions = json.loads(answer)["conditions"]
        found = [(str(c["field"]), str(c["op"]), str(c["value"]).strip()) for c in conditions]
    except (ValueError, KeyError, TypeError) as exc:
        raise AIError("The model's answer could not be read. Try asking in other words.") from exc
    clauses: list[str] = []
    for field, op, value in found:
        if field in numbers:
            sensible = op in _OPERATORS and _is_number(value)
        elif field == "attributes.status":
            sensible = op in _TEXT_OPERATORS and value in _STATUSES
        else:
            sensible = field in texts and op in _TEXT_OPERATORS and bool(value)
        if not sensible:
            raise AIError(
                f"The model's answer made no sense ({field} {op} {value})."
                " Try asking in other words."
            )
        if field not in numbers:
            value = f'"{value}"' if "'" in value else f"'{value}'"
        clause = f"{field} {op} {value}"
        if clause not in clauses:
            clauses.append(clause)
    if not clauses:
        raise InvalidInputError(
            "That question could not be turned into a search. Name a metric, parameter, tag or"
            " status, e.g. runs with loss below 0.5."
        )
    filter_string = " and ".join(clauses)
    parse_filter(filter_string)
    return filter_string


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


# -- explanations ------------------------------------------------------------


def explain(
    workspace: Workspace,
    run_ids: str | Sequence[str],
    metric: str | None = None,
    higher_is_better: bool | None = None,
) -> Explanation:
    """Explain one run (why it failed, if it did), or compare several.

    Runs are compared by ``metric``. By default a metric they share is chosen, and whether
    higher is better is guessed from its name.
    """
    ids = [run_ids] if isinstance(run_ids, str) else list(dict.fromkeys(run_ids))
    if not 1 <= len(ids) <= MAX_COMPARED:
        raise InvalidInputError(f"Choose between 1 and {MAX_COMPARED} runs to explain.")
    runs = [_get_run(workspace, run_id) for run_id in ids]
    if len(runs) > 1:
        facts = comparison_facts(runs, metric, higher_is_better)
        task = "Explain in 2 to 4 sentences how these runs compare and what seems to matter."
        return _write(task, facts)
    if runs[0].status == FAILED:
        return _explain_failure(workspace, runs[0])
    task = "Explain in 2 to 4 sentences what this training run did and how it went."
    return _write(task, run_facts(workspace, runs[0]))


def explain_drift(
    workspace: Workspace,
    reference: str,
    current: str,
    threshold: float = monitoring.DEFAULT_THRESHOLD,
) -> Explanation:
    """Explain what changed between two datasets."""
    report = monitoring.drift_report(workspace, reference, current, threshold)
    if not report:
        raise InvalidInputError("The two datasets have no numeric columns in common.")
    drifted = [item.column for item in report if item.drifted]
    facts = [
        f"Dataset {current!r} (new data) was compared with {reference!r} (reference data).",
        f"Columns that moved past the alert level: {', '.join(drifted) or 'none'}.",
    ]
    for item in sorted(report, key=lambda item: -item.psi):
        size = "no real" if item.psi < 0.1 else "a small" if item.psi < 0.2 else "a large"
        facts.append(
            f"{item.column}: {size} shift; its average went from {_number(item.reference_mean)}"
            f" to {_number(item.current_mean)}."
        )
    task = (
        "Explain in 2 to 4 sentences what changed in the data and why it could matter for a model"
        " trained on the reference data. Do not guess the cause."
    )
    return _write(task, facts)


def draft_notes(workspace: Workspace, run_id: str) -> Explanation:
    """Suggest notes for a run. Nothing is saved: edit the text, then use ``set_notes``."""
    task = "Write 2 or 3 sentences of notes for a lab notebook about this run, in the past tense."
    return _write(task, run_facts(workspace, _get_run(workspace, run_id)))


def draft_description(workspace: Workspace, name: str) -> Explanation:
    """Suggest a description for a registered model. Nothing is saved."""
    model = workspace.registry.get_model(name)
    if model is None:
        raise NotFoundError(f"No registered model named {name!r}.")
    facts = [f"The model is called {name!r} and has {len(model.versions)} version(s)."]
    chosen = next((v for v in model.versions if "production" in v.aliases), model.latest)
    if chosen is not None:
        role = "in production" if "production" in chosen.aliases else "the newest"
        facts.append(f"Version {chosen.version} is {role}.")
        run = workspace.tracking.get_run(chosen.run_id)
        if run is not None:
            facts += [f"Version {chosen.version}: {fact}" for fact in _values(run)]
    task = (
        "Write 1 or 2 sentences describing this registered model for a colleague. Do not guess"
        " what it is used for."
    )
    return _write(task, facts)


def find_error(workspace: Workspace, run: Run) -> tuple[Run, str] | None:
    """The saved error of a failed run, or of the child run (step or trial) that broke it."""
    for child in workspace.tracking.list_child_runs(run.id):
        if child.status == FAILED:
            found = find_error(workspace, child)
            if found is not None:
                return found
    file = workspace.tracking.artifact_path(run.id, ERROR_FILE)
    return (run, file.read_text(encoding="utf-8")) if file.is_file() else None


def run_facts(workspace: Workspace, run: Run) -> list[str]:
    """What is known about one run, including how each metric moved."""
    facts = [f"The run is called {run.name!r} and its status is {run.status}.", *_values(run)]
    for key in sorted(run.metrics):
        points = workspace.tracking.metric_history(run.id, key)
        if len(points) < 2:
            continue
        first, last = points[0], points[-1]
        fact = f"{key} went from {_number(first.value)} at step {first.step}"
        fact += f" to {_number(last.value)} at step {last.step}"
        higher = guess_direction(key)
        if higher is not None:
            best = (max if higher else min)(points, key=lambda point: point.value)
            better = last.value > first.value if higher else last.value < first.value
            if best.value == last.value:
                fact += ", its best value" if better else ", so it did not improve"
            else:
                fact += f", but it was best at step {best.step} ({_number(best.value)})"
                fact += " and got worse after that"
        facts.append(fact + ".")
    return facts


def comparison_facts(
    runs: Sequence[Run], metric: str | None = None, higher_is_better: bool | None = None
) -> list[str]:
    """Which run is best and which settings differ, worked out without a model."""
    repeated = {name for name, count in Counter(run.name for run in runs).items() if count > 1}
    names = {r.id: f"{r.name} ({r.id[:8]})" if r.name in repeated else r.name for r in runs}
    differing = [
        key
        for key in sorted({key for run in runs for key in run.params})
        if len({run.params.get(key) for run in runs}) > 1
    ]
    facts = [f"Settings that differ: {', '.join(differing) or 'none'}."]

    chosen = metric or _shared_metric(runs)
    scored = [run for run in runs if chosen is not None and chosen in run.metrics]
    if metric is not None and not scored:
        raise InvalidInputError(f"None of these runs has a metric named {metric!r}.")
    if chosen is None:
        facts.append("The runs share no metric, so they cannot be ranked.")
    else:
        higher = guess_direction(chosen) if higher_is_better is None else higher_is_better
        if higher is None:
            facts.append(f"It is not known if a high {chosen} is good, so no best run was chosen.")
            ranked = list(scored)
        else:
            ranked = sorted(scored, key=lambda run: run.metrics[chosen], reverse=higher)
            facts.append(f"Runs are ranked by {chosen}, where {_word(higher)} is better.")
            facts.append(f"Best run: {names[ranked[0].id]}.")
            if ranked[-1].metrics[chosen] != ranked[0].metrics[chosen]:
                facts.append(f"Worst run: {names[ranked[-1].id]}.")
            facts += _trends(ranked, differing, chosen, higher)
        runs = [*ranked, *(run for run in runs if run not in scored)]
    for run in runs:
        values = [f"{key}={_short(run.params.get(key, 'not set'))}" for key in differing]
        values += [f"{key}={_number(value)}" for key, value in sorted(run.metrics.items())]
        note = " (this run failed)" if run.status == FAILED else ""
        facts.append(f"{names[run.id]}{note}: {', '.join(values) or 'nothing logged'}.")
    return facts


def guess_direction(metric: str) -> bool | None:
    """True if higher is better, False if lower is, None if the name does not say."""
    words = set(re.split(r"[^a-z0-9]+", metric.lower()))
    lower, higher = bool(words & _LOWER_IS_BETTER), bool(words & _HIGHER_IS_BETTER)
    return None if lower == higher else higher


def _shared_metric(runs: Sequence[Run]) -> str | None:
    shared = set.intersection(*(set(run.metrics) for run in runs))

    def rank(name: str) -> tuple[bool, bool, str]:
        held_out = bool(set(re.split(r"[^a-z0-9]+", name.lower())) & _HELD_OUT)
        return guess_direction(name) is None, not held_out, name

    return min(shared, key=rank, default=None)


def _trends(
    ranked: Sequence[Run], differing: Sequence[str], metric: str, higher: bool
) -> list[str]:
    """If one numeric setting explains the whole ranking, say so. Three runs are the minimum:
    two points always make a line."""
    if len(ranked) < 3 or len(differing) != 1:
        return []
    key = differing[0]
    texts = [run.params.get(key, "") for run in ranked]
    scores = [run.metrics[metric] for run in ranked]
    if not all(_is_number(text) for text in texts) or len(set(scores)) < len(scores):
        return []
    values = [float(text) for text in texts]
    for better, ordered in (("larger", sorted(values, reverse=True)), ("smaller", sorted(values))):
        if values == ordered and len(set(values)) == len(values):
            return [f"In these runs, a {better} {key} always gave a better {metric}."]
    return [f"In these runs, {metric} does not simply rise or fall with {key}."]


def _explain_failure(workspace: Workspace, run: Run) -> Explanation:
    found = find_error(workspace, run)
    if found is None:
        raise InvalidInputError(
            "No error was saved for this run. Errors are saved when a run fails inside"
            " 'with lab.start_run():', from this version on."
        )
    broken, error = found
    lines = error.strip().splitlines()
    facts = [f"The run {run.name!r} failed."]
    if broken.id != run.id:
        facts.append(f"The part that broke is {broken.name!r}.")
    facts.append(f"Error: {_short(lines[-1] if lines else 'unknown', 300)}")
    frames = list(_FRAME.finditer(error))
    if frames:
        last = frames[-1]
        file = re.split(r"[\\/]", last["file"])[-1]
        facts.append(f"It happened in {file}, line {last['line']}, in {last['where']}.")
    facts += _values(broken)
    task = (
        "Explain in 2 to 4 sentences what this error means, its most likely cause and how to fix"
        " it. Say so if you are not sure."
    )
    return _write(task, facts, extra=f"Traceback:\n{error.strip()[-_MAX_ERROR:]}")


def _get_run(workspace: Workspace, run_id: str) -> Run:
    run = workspace.tracking.get_run(run_id)
    if run is None:
        raise NotFoundError(f"Run {run_id!r} does not exist.")
    return run


def _values(run: Run) -> list[str]:
    facts = []
    if run.params:
        listed = [f"{key}={_short(value)}" for key, value in list(run.params.items())[:40]]
        facts.append(f"Settings: {', '.join(listed)}.")
    if run.metrics:
        listed = [f"{key}={_number(v)}" for key, v in sorted(run.metrics.items())[:40]]
        facts.append(f"Final metrics: {', '.join(listed)}.")
    return facts


def _short(value: Any, length: int = 100) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= length else text[: length - 3] + "..."


def _number(value: float) -> str:
    return f"{value:,.0f}" if 10_000 <= abs(value) < 1e15 else f"{value:.4g}"


def _word(higher: bool) -> str:
    return "higher" if higher else "lower"


def _write(task: str, facts: list[str], extra: str = "") -> Explanation:
    listed = "\n".join(f"- {fact}" for fact in facts)[:_MAX_FACTS]
    text, model = ollama.generate(f"{task} {_STYLE}\n\nFacts:\n{listed}\n\n{extra}".strip())
    return Explanation(facts, text.replace("**", ""), model)
