"""Input validation shared by the learning transport and evaluator."""

from __future__ import annotations

import json
from typing import Any, TypeGuard


class LearningInputError(ValueError):
    """Invalid or unsupported input; messages never include input values."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise LearningInputError(code)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in out, "duplicate JSON key")
        out[key] = value
    return out


def _bad_constant(_: str) -> None:
    raise LearningInputError("invalid JSON constant")


def _json(raw: bytes) -> dict[str, Any]:
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_constant=_bad_constant)
    _require(isinstance(obj, dict), "expected JSON object")
    return obj


def _integer(value: Any, low: int, high: int) -> TypeGuard[int]:
    return type(value) is int and low <= value <= high


def _bytes(value: Any, limit: int) -> TypeGuard[str]:
    if not isinstance(value, str) or len(value) > limit:
        return False
    try:
        return len(value.encode("utf-8")) <= limit
    except UnicodeError:
        return False
