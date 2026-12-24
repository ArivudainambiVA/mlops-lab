"""Local model serving: a small HTTP API around a logged or registered model.

``POST /invocations`` with ``{"inputs": [...]}`` returns ``{"predictions": [...]}``. Every call
is recorded in the ``predictions`` table, which the Monitoring page reads.
"""

from __future__ import annotations

import pickle
import time
from typing import Annotated, Any

from fastapi import Body, FastAPI, HTTPException

from mlops_lab.errors import InvalidInputError
from mlops_lab.workspace import Workspace


def load_model(workspace: Workspace, uri: str) -> Any:
    data = workspace.registry.resolve_model_file(uri).read_bytes()
    try:
        model = pickle.loads(data)
    except (ImportError, AttributeError) as exc:
        raise InvalidInputError(
            f"Cannot load the model at {uri!r}: {exc}. Define its class in a module (not in the"
            " training script itself) and run this command from the folder that holds the module."
        ) from exc
    if not callable(getattr(model, "predict", None)):
        raise InvalidInputError(f"The model at {uri!r} has no predict() method.")
    return model


def predict(workspace: Workspace, uri: str, inputs: list[Any]) -> list[Any]:
    """Run a model on a list of inputs and record the call."""
    model = load_model(workspace, uri)
    started = time.perf_counter()
    outputs = _plain(model.predict(inputs))
    latency = (time.perf_counter() - started) * 1000
    record_prediction(workspace, uri, inputs, outputs, latency)
    return outputs


def record_prediction(
    workspace: Workspace, uri: str, inputs: Any, outputs: Any, latency_ms: float
) -> None:
    import json

    from mlops_lab.db import utc_now

    version = workspace.registry.resolve_version(uri)
    name = version.model_name if version else uri
    number = version.version if version else 0
    with workspace.db.connect() as conn:
        conn.execute(
            "INSERT INTO predictions (model_name, version, inputs, outputs, latency_ms, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                name,
                number,
                json.dumps(inputs, default=str),
                json.dumps(outputs, default=str),
                latency_ms,
                utc_now(),
            ),
        )


def batch_predict(workspace: Workspace, uri: str, rows: list[list[Any]]) -> list[Any]:
    return predict(workspace, uri, rows)


def create_serving_app(workspace: Workspace, uri: str) -> FastAPI:
    """Build the API for one model. The model is loaded once, at startup."""
    model = load_model(workspace, uri)  # fail now, not on the first request
    app = FastAPI(title="mlops-lab model server", docs_url="/docs", openapi_url="/openapi.json")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": uri}

    @app.post("/invocations")
    def invocations(
        payload: Annotated[dict[str, Any], Body()],
    ) -> dict[str, Any]:
        inputs = payload.get("inputs")
        if not isinstance(inputs, list):
            raise HTTPException(status_code=400, detail='Send a JSON body like {"inputs": [...]}.')
        started = time.perf_counter()
        try:
            outputs = _plain(model.predict(inputs))
        except Exception as exc:  # the model's own error is the most useful message
            raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc
        record_prediction(workspace, uri, inputs, outputs, (time.perf_counter() - started) * 1000)
        return {"predictions": outputs}

    return app


def _plain(outputs: Any) -> list[Any]:
    if hasattr(outputs, "tolist"):
        outputs = outputs.tolist()
    return list(outputs)
