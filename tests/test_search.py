from __future__ import annotations

import pytest

from mlops_lab.errors import InvalidInputError
from mlops_lab.models import FAILED, FINISHED, Run
from mlops_lab.search import parse_filter, search_runs


def _run(
    name: str,
    metrics: dict[str, float] | None = None,
    params: dict[str, str] | None = None,
    tags: dict[str, str] | None = None,
    status: str = FINISHED,
) -> Run:
    return Run(
        id=f"id-{name}",
        experiment_id=1,
        name=name,
        status=status,
        start_time="2024-01-01T00:00:00+00:00",
        end_time=None,
        params=params or {},
        tags=tags or {},
        metrics=metrics or {},
    )


@pytest.fixture
def runs() -> list[Run]:
    return [
        _run("a", {"loss": 0.2}, {"lr": "0.01"}, {"team": "data"}),
        _run("b", {"loss": 0.9}, {"lr": "0.1"}, {"team": "ml"}),
        _run("c", {}, {"lr": "0.5"}, {"team": "data"}, status=FAILED),
    ]


def _names(found: list[Run]) -> list[str]:
    return [run.name for run in found]


def test_empty_filter_keeps_every_run_in_order(runs: list[Run]) -> None:
    assert _names(search_runs(runs)) == ["a", "b", "c"]


def test_numeric_comparisons(runs: list[Run]) -> None:
    assert _names(search_runs(runs, "metrics.loss < 0.5")) == ["a"]
    assert _names(search_runs(runs, "metrics.loss >= 0.9")) == ["b"]
    assert _names(search_runs(runs, "metrics.loss <= 0.9")) == ["a", "b"]


def test_params_are_numbers_when_unquoted_and_text_when_quoted(runs: list[Run]) -> None:
    assert _names(search_runs(runs, "params.lr = 0.1")) == ["b"]
    assert _names(search_runs(runs, "params.lr = '0.1'")) == ["b"]
    assert _names(search_runs(runs, "params.lr > 0.05")) == ["b", "c"]


def test_tags_and_attributes(runs: list[Run]) -> None:
    assert _names(search_runs(runs, "tags.team = 'data'")) == ["a", "c"]
    assert _names(search_runs(runs, "tags.team != 'data'")) == ["b"]
    assert _names(search_runs(runs, "attributes.status = FAILED")) == ["c"]
    assert _names(search_runs(runs, "attributes.name = 'b'")) == ["b"]


def test_clauses_are_combined_with_and(runs: list[Run]) -> None:
    found = search_runs(runs, "tags.team = 'data' AND metrics.loss < 1")
    assert _names(found) == ["a"]


def test_runs_without_a_field_match_only_not_equal(runs: list[Run]) -> None:
    assert _names(search_runs(runs, "metrics.loss < 1")) == ["a", "b"]  # c has no loss
    assert _names(search_runs(runs, "metrics.loss != 1")) == ["a", "b", "c"]


def test_order_by_sorts_and_puts_missing_values_last(runs: list[Run]) -> None:
    assert _names(search_runs(runs, order_by="metrics.loss")) == ["a", "b", "c"]
    assert _names(search_runs(runs, order_by="metrics.loss", descending=True)) == ["b", "a", "c"]
    assert _names(search_runs(runs, order_by="params.lr", descending=True)) == ["c", "b", "a"]


def test_limit_keeps_the_first_matches(runs: list[Run]) -> None:
    assert _names(search_runs(runs, order_by="metrics.loss", limit=1)) == ["a"]


@pytest.mark.parametrize(
    "bad",
    [
        "loss < 0.5",
        "metrics.loss ~ 1",
        "attributes.colour = 'red'",
        "params.lr = 0.05 or tags.x = 1",
    ],
)
def test_unreadable_filters_explain_what_went_wrong(bad: str) -> None:
    with pytest.raises(InvalidInputError):
        parse_filter(bad)


def test_values_with_spaces_must_be_quoted() -> None:
    assert parse_filter("tags.team = 'data science'")[0].value == "data science"
    with pytest.raises(InvalidInputError, match="joined with 'and'"):
        parse_filter("params.lr = 0.05 or tags.x = 1")


def test_error_messages_are_helpful() -> None:
    with pytest.raises(InvalidInputError, match=r"Cannot read 'loss < 0\.5'"):
        parse_filter("loss < 0.5")
    with pytest.raises(InvalidInputError, match="Unknown attribute 'colour'"):
        parse_filter("attributes.colour = 'red'")
    with pytest.raises(InvalidInputError, match="Cannot order by"):
        search_runs([], order_by="loss")


def test_quoted_values_may_contain_and() -> None:
    clauses = parse_filter("tags.team = 'research and dev' and metrics.loss < 1")
    assert [clause.value for clause in clauses] == ["research and dev", 1.0]


@pytest.mark.parametrize("bad", ["tags.a = 'x' or tags.b = 'y'", "tags.a = 'x' or tags.b = 5"])
def test_or_between_quoted_values_is_refused(bad: str) -> None:
    with pytest.raises(InvalidInputError, match="joined with 'and'"):
        parse_filter(bad)
