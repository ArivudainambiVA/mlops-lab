from __future__ import annotations

from typing import Any

import pytest

from mlops_lab import llm
from mlops_lab.errors import InvalidInputError, NotFoundError
from mlops_lab.workspace import Workspace


def test_prompt_versions_increase_and_latest_is_default(workspace: Workspace) -> None:
    assert llm.register_prompt(workspace, "qa", "Answer: {question}") == 1
    assert llm.register_prompt(workspace, "qa", "Answer briefly: {question}") == 2
    assert llm.get_prompt(workspace, "qa")["version"] == 2
    assert llm.get_prompt(workspace, "qa", 1)["template"] == "Answer: {question}"
    assert llm.list_prompts(workspace) == [{"name": "qa", "latest": 2, "versions": 2}]


def test_missing_prompt_is_not_found(workspace: Workspace) -> None:
    with pytest.raises(NotFoundError):
        llm.get_prompt(workspace, "nope")


def test_rendering_reports_the_missing_placeholder() -> None:
    assert llm.render_prompt("Hi {name}", name="Ada") == "Hi Ada"
    with pytest.raises(InvalidInputError, match="'name'"):
        llm.render_prompt("Hi {name}")
    assert llm.placeholders("{a} and {b} and {a}") == ["a", "b"]


def test_traces_are_stored_newest_first(workspace: Workspace) -> None:
    llm.record_trace(workspace, "qa", "p1", "r1", 10.0)
    llm.record_trace(workspace, "qa", "p2", "r2", 20.0)
    traces = llm.list_traces(workspace, "qa")
    assert [t["prompt"] for t in traces] == ["p2", "p1"]


def test_evaluate_scores_and_lists_failures() -> None:
    answers = {"2+2": "4", "capital of France": "Paris"}
    result = llm.evaluate(
        [{"input": "2+2", "expected": "4"}, {"input": "capital of France", "expected": "Lyon"}],
        lambda question: answers[question],
    )
    assert result.score == 0.5
    assert result.cases == 2
    assert result.failures == [
        {"input": "capital of France", "expected": "Lyon", "actual": "Paris"}
    ]


def test_evaluation_needs_cases() -> None:
    with pytest.raises(InvalidInputError):
        llm.evaluate([], lambda text: text)


def test_sdk_evaluate_logs_accuracy_to_the_run(lab: Any, workspace: Workspace) -> None:
    with lab.start_run() as run:
        lab.evaluate([{"input": "a", "expected": "a"}], lambda text: text)
    stored = workspace.tracking.get_run(run.id)
    assert stored is not None
    assert stored.metrics == {"accuracy": 1.0}


def test_sdk_traces_link_to_the_active_run(lab: Any, workspace: Workspace) -> None:
    lab.register_prompt("qa", "Answer: {question}")
    with lab.start_run() as run:
        lab.trace("qa", "Answer: why?", "because", 12.0)
    (trace,) = llm.list_traces(workspace, "qa")
    assert trace["run_id"] == run.id


@pytest.mark.parametrize("template", ["Answer: {}", 'Reply as {"a": {question}'])
def test_malformed_templates_are_explained(template: str) -> None:
    with pytest.raises(InvalidInputError):
        llm.render_prompt(template, question="why")
