"""AI help from Python, as ``lab.ai``. It needs Ollama (https://ollama.com) running locally.

    lab.ai.search("runs with loss below 0.5").runs
    print(lab.ai.explain(run_id).text)

The text is written by a small language model and may be wrong. The ``facts`` next to it are not:
mlops-lab calculated them.
"""

from __future__ import annotations

from collections.abc import Sequence

from mlops_lab import assistant, ollama
from mlops_lab.assistant import Explanation, SearchAnswer
from mlops_lab.monitoring import DEFAULT_THRESHOLD
from mlops_lab.ollama import Status
from mlops_lab.sdk import get_workspace

__all__ = [
    "Explanation",
    "SearchAnswer",
    "Status",
    "draft_description",
    "draft_notes",
    "explain",
    "explain_drift",
    "search",
    "status",
]


def status() -> Status:
    """Whether AI help is available, with the model it uses or the reason it is not."""
    return ollama.status()


def search(question: str, experiment: str | None = None, limit: int | None = 100) -> SearchAnswer:
    """Find runs with a question. Check ``.filter`` to see how the question was understood."""
    return assistant.search(get_workspace(), question, experiment, limit)


def explain(
    run_ids: str | Sequence[str],
    metric: str | None = None,
    higher_is_better: bool | None = None,
) -> Explanation:
    """Explain one run (or why it failed), or compare several."""
    return assistant.explain(get_workspace(), run_ids, metric, higher_is_better)


def explain_drift(
    reference: str, current: str, threshold: float = DEFAULT_THRESHOLD
) -> Explanation:
    """Explain what changed between two logged datasets."""
    return assistant.explain_drift(get_workspace(), reference, current, threshold)


def draft_notes(run_id: str) -> Explanation:
    """Suggest notes for a run. Nothing is saved."""
    return assistant.draft_notes(get_workspace(), run_id)


def draft_description(name: str) -> Explanation:
    """Suggest a description for a registered model. Nothing is saved."""
    return assistant.draft_description(get_workspace(), name)
