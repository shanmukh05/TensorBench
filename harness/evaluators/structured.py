"""Strict decoding and field-level credit for structured benchmark answers."""

import json
import math
from typing import Any

from harness.models_schema import VerificationResult


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate key {key!r}")
        obj[key] = value
    return obj


def _number(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Non-finite number")
    return value


def parse_object(text: str) -> dict[str, Any]:
    value = json.loads(text, object_pairs_hook=_unique, parse_constant=_number, parse_float=_number)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    # Lone surrogates cannot be serialized into a UTF-8 result file.
    json.dumps(value, ensure_ascii=False).encode("utf-8")
    return value


def exact_match(actual: Any, expected: Any) -> bool:
    # Python otherwise treats True as 1, including inside lists and dictionaries.
    if type(expected) is float and type(actual) is int:
        return actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            exact_match(actual[k], v) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            exact_match(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


def grade_fields(name: str, data: dict, expected: dict) -> VerificationResult:
    if not expected:
        raise ValueError("Missing answer key")
    checks = {k: k in data and exact_match(data[k], v) for k, v in expected.items()}
    extras = sorted(data.keys() - expected.keys())
    hits = sum(checks.values())
    return VerificationResult(
        verifier=name,
        passed=all(checks.values()) and not extras,
        score=round(hits / (len(expected) + len(extras)), 3),
        summary=f"{hits}/{len(expected)} fields correct, {len(extras)} unexpected",
        details={"checks": checks, "extra_keys": extras},
    )
