from __future__ import annotations

from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult

EXPECTED = {
    "shipment_id": "K-17",
    "destination": "Lima",
    "ship_date": "2027-05-02",
    "boxes": 7,
    "total_pieces": 53,
    "carrier": None,
}


def verify(artifact: str, **_: Any) -> VerificationResult:
    try:
        data = parse_object(artifact)
    except Exception as exc:
        return VerificationResult(
            verifier="wrt_04_multilingual_dispatch",
            passed=False,
            score=0.0,
            summary=f"Invalid JSON: {exc}",
        )
    return grade_fields("wrt_04_multilingual_dispatch", data, EXPECTED)
