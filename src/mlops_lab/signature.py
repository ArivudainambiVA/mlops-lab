"""Model signatures and flavor metadata. A signature describes what a model expects as input,
inferred from an example. It is saved next to the model so people (and the server) can check it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _kind(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "text"
    return type(value).__name__


def describe(example: Any) -> dict[str, Any]:
    """Describe the shape and types of an example input."""
    if isinstance(example, Mapping):
        return {"type": "record", "fields": {str(k): _kind(v) for k, v in example.items()}}
    if isinstance(example, Sequence) and not isinstance(example, str) and example:
        first = example[0]
        if isinstance(first, Mapping):
            return {"type": "records", "fields": {str(k): _kind(v) for k, v in first.items()}}
        if isinstance(first, Sequence) and not isinstance(first, str):
            return {"type": "rows", "columns": len(first), "dtypes": [_kind(v) for v in first]}
        return {"type": "array", "dtypes": [_kind(v) for v in example]}
    return {"type": "scalar", "dtype": _kind(example)}


def flavor_metadata(model: object, input_example: Any = None) -> dict[str, Any]:
    """What is saved in ``MLmodel.json`` next to a model."""
    return {
        "flavor": "pickle",
        "model_file": "model.pkl",
        "estimator": type(model).__qualname__,
        "predict": callable(getattr(model, "predict", None)),
        "signature": None if input_example is None else {"inputs": describe(input_example)},
    }
