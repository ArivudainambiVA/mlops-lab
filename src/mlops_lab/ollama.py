"""A small client for Ollama (https://ollama.com), which runs language models on your machine.

Ollama is optional: only the AI helpers need it. Two environment variables change the defaults:

- ``MLOPS_LAB_AI_URL``: where Ollama listens (default ``http://127.0.0.1:11434``), or ``off``.
- ``MLOPS_LAB_AI_MODEL``: the model to use (default: the first one that is installed).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from mlops_lab.errors import AIError

URL_ENV_VAR = "MLOPS_LAB_AI_URL"
MODEL_ENV_VAR = "MLOPS_LAB_AI_MODEL"
DEFAULT_URL = "http://127.0.0.1:11434"
_LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
_STATUS_SECONDS = 30.0
_CONTEXT_TOKENS = 8192
_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)
_status_cache: dict[tuple[str, str], tuple[float, Status]] = {}


@dataclass(frozen=True)
class Status:
    available: bool
    model: str = ""
    reason: str = ""  # why it is not available, and what to do about it


def status() -> Status:
    """Whether the AI helpers can be used. Remembered briefly, so pages can ask every time."""
    key = (os.environ.get(URL_ENV_VAR, ""), os.environ.get(MODEL_ENV_VAR, ""))
    checked, known = _status_cache.get(key, (0.0, None))
    if known is None or time.monotonic() - checked > _STATUS_SECONDS:
        known = _check()
        _status_cache[key] = (time.monotonic(), known)
    return known


def generate(
    prompt: str,
    schema: dict[str, Any] | None = None,
    max_tokens: int = 300,
    timeout: float = 180,
) -> tuple[str, str]:
    """Return ``(answer, model name)``. ``schema`` is a JSON schema the answer has to follow."""
    current = status()
    if not current.available:
        raise AIError(current.reason)
    body: dict[str, Any] = {
        "model": current.model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        # Temperature 0 and a fixed seed: the same question gets the same answer.
        "options": {
            "temperature": 0,
            "seed": 0,
            "num_predict": max_tokens,
            "num_ctx": _CONTEXT_TOKENS,
        },
    }
    if schema is not None:
        body["format"] = schema
    try:
        reply = _call("/api/generate", body, timeout)
    except AIError:
        _status_cache.clear()  # it may have stopped since the last check
        raise
    answer = _THINKING.sub("", str(reply.get("response", ""))).strip()
    if not answer:
        raise AIError(f"The model {current.model!r} gave an empty answer. Try another model.")
    return answer, current.model


def _check() -> Status:
    if os.environ.get(URL_ENV_VAR, "").strip().lower() == "off":
        return Status(False, reason=f"AI help is turned off ({URL_ENV_VAR}=off).")
    try:
        found = _call("/api/tags", None, timeout=0.5 if _is_local(_base_url()) else 3)
    except AIError as exc:
        return Status(False, reason=str(exc))
    listed = found.get("models")
    models = [str(m.get("name", "")) for m in listed] if isinstance(listed, list) else []
    wanted = os.environ.get(MODEL_ENV_VAR, "").strip()
    if wanted:
        if wanted in models or f"{wanted}:latest" in models:
            return Status(True, wanted)
        return Status(False, reason=f"Model {wanted!r} is missing. Run: ollama pull {wanted}")
    usable = [name for name in models if name and "embed" not in name]  # those only make vectors
    if not usable:
        return Status(False, reason="Ollama has no models yet. Run: ollama pull llama3.2:3b")
    return Status(True, usable[0])


def _base_url() -> str:
    url = os.environ.get(URL_ENV_VAR, "").strip() or DEFAULT_URL
    if "://" not in url:
        url = f"http://{url}"
    if urlsplit(url).scheme not in ("http", "https"):
        raise AIError(f"{URL_ENV_VAR} must start with http:// or https://, got {url!r}.")
    return url.rstrip("/")


def _is_local(url: str) -> bool:
    return urlsplit(url).hostname in _LOCAL_HOSTS


def _call(path: str, body: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    base = _base_url()
    request = urllib.request.Request(
        base + path,
        None if body is None else json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    # A company proxy cannot reach this machine's own loopback address, so go around it.
    direct = [urllib.request.ProxyHandler({})] if _is_local(base) else []
    opener = urllib.request.build_opener(*direct)
    try:
        with opener.open(request, timeout=timeout) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as exc:
        with exc:
            detail = exc.read(500).decode("utf-8", "replace")
        raise AIError(f"Ollama answered with an error ({exc.code}): {detail}") from exc
    except TimeoutError as exc:
        raise AIError(f"Ollama at {base} took too long to answer.") from exc
    except OSError as exc:
        raise AIError(
            f"Ollama is not running at {base}. Install it from https://ollama.com, start it, and"
            " run: ollama pull llama3.2:3b"
        ) from exc
    except ValueError as exc:
        raise AIError(f"The answer from {base} was not JSON. Is that Ollama?") from exc
    if not isinstance(reply, dict):
        raise AIError(f"The answer from {base} was not understood. Is that Ollama?")
    return reply
