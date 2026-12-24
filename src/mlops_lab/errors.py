"""Errors that describe a user mistake, as opposed to a bug. The UI turns them into
404 and 400 pages; anything else is allowed to surface as a real server error."""

from __future__ import annotations


class NotFoundError(LookupError):
    """The requested experiment, run, artifact or model does not exist."""


class InvalidInputError(ValueError):
    """The caller supplied a value that is not acceptable."""


class AIError(RuntimeError):
    """AI help is not available, or the model gave an answer that cannot be used."""
