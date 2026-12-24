"""Find runs with a filter such as ``metrics.loss < 0.5 and tags.team = 'data'``.

A filter is one or more clauses joined by ``and``. A clause names a field and compares it:

- ``metrics.<name>``, ``params.<name>`` and ``tags.<name>`` look up a value by name.
- ``attributes.name``, ``attributes.status``, ``attributes.start_time`` and ``attributes.end_time``
  are the run's own fields.

A value written without quotes is compared as a number when it looks like one. Quote a value that
contains spaces or the word ``and``.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from mlops_lab.errors import InvalidInputError
from mlops_lab.models import Run

ATTRIBUTES = ("name", "status", "start_time", "end_time")
_FIELD = r"(?P<scope>metrics|params|tags|attributes)\.(?P<key>[\w.\-]+)"
_CLAUSE = re.compile(
    rf"\s*{_FIELD}\s*(?P<op>!=|<=|>=|=|<|>)\s*"
    r"""(?P<value>'[^']*'|"[^"]*"|.+?)(?P<next>\s+(?i:and)\s+|\s*$)"""
)
_ORDER = re.compile(rf"^\s*{_FIELD}\s*$")
_AND = re.compile(r"\s+and\s+", re.IGNORECASE)
_INNER_QUOTE = re.compile(r"""^(['"]).*\1\s.*\1$""")  # 'a' or tags.x = 'b'
_OPERATORS: dict[str, Callable[[Any, Any], bool]] = {
    "=": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


@dataclass(frozen=True)
class Clause:
    scope: str
    key: str
    op: str
    value: float | str


def parse_filter(filter_string: str) -> list[Clause]:
    """Split a filter into clauses. Raises ``InvalidInputError`` if a clause cannot be read."""
    if not filter_string.strip():
        return []
    clauses = []
    position, more = 0, True
    while more:
        match = _CLAUSE.match(filter_string, position)
        if match is None:
            part = _AND.split(filter_string[position:])[0].strip()
            raise InvalidInputError(f"Cannot read {part!r}. Example: metrics.loss < 0.5")
        position, more = match.end(), bool(match["next"].strip())
        _check_field(match["scope"], match["key"])
        raw = match["value"]
        quoted = raw[0] in "'\"" and raw[-1] == raw[0] and not _INNER_QUOTE.match(raw)
        if " " in raw and not quoted:
            raise InvalidInputError(
                f"Put {raw!r} in quotes, e.g. tags.team = 'data science'. "
                "Clauses can only be joined with 'and'."
            )
        value = _parse_value(raw)
        clauses.append(Clause(match["scope"], match["key"], match["op"], value))
    return clauses


def search_runs(
    runs: Sequence[Run],
    filter_string: str = "",
    order_by: str | None = None,
    descending: bool = False,
    limit: int | None = None,
) -> list[Run]:
    """Return the runs that match ``filter_string``, sorted by ``order_by`` if it is given."""
    clauses = parse_filter(filter_string)
    found = [run for run in runs if all(_matches(run, clause) for clause in clauses)]
    if order_by is not None:
        found = _sort(found, order_by, descending)
    return found if limit is None else found[:limit]


def _matches(run: Run, clause: Clause) -> bool:
    actual = _lookup(run, clause.scope, clause.key)
    if actual is None:  # a run without the field matches only "!="
        return clause.op == "!="
    compare = _OPERATORS[clause.op]
    if isinstance(clause.value, float):
        number = _as_number(actual)
        if number is None:
            return clause.op == "!="
        return bool(compare(number, clause.value))
    return bool(compare(str(actual), clause.value))


def _sort(runs: list[Run], order_by: str, descending: bool) -> list[Run]:
    """Runs without the field go last, whichever direction is chosen."""
    match = _ORDER.match(order_by)
    if match is None:
        raise InvalidInputError(f"Cannot order by {order_by!r}. Example: metrics.loss")
    _check_field(match["scope"], match["key"])
    scope, key = match["scope"], match["key"]
    present = [run for run in runs if _lookup(run, scope, key) is not None]
    missing = [run for run in runs if _lookup(run, scope, key) is None]
    present.sort(key=lambda run: _sort_key(_lookup(run, scope, key)), reverse=descending)
    return present + missing


def _sort_key(value: Any) -> tuple[int, float, str]:
    number = _as_number(value)
    if number is not None:
        return (0, number, "")
    return (1, 0.0, str(value))


def _lookup(run: Run, scope: str, key: str) -> Any:
    if scope == "metrics":
        return run.metrics.get(key)
    if scope == "params":
        return run.params.get(key)
    if scope == "tags":
        return run.tags.get(key)
    return getattr(run, key)


def _check_field(scope: str, key: str) -> None:
    if scope == "attributes" and key not in ATTRIBUTES:
        raise InvalidInputError(f"Unknown attribute {key!r}. Use one of: {', '.join(ATTRIBUTES)}.")


def _parse_value(text: str) -> float | str:
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    try:
        return float(text)
    except ValueError:
        return text


def _as_number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
