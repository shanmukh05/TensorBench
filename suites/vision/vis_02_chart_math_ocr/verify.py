from __future__ import annotations

from typing import Any

from harness.evaluators.structured import parse_object
from harness.models_schema import VerificationResult

# Ground truth baked into scripts/generate_vision_assets.py (VIS_02_HTML):
# Displayed Cloud API ($M): Q1=25, Q2=35*, Q3=44, Q4=39
# Footnote restatement: Q2 Cloud restated by -$3M -> Q2=32
# Restated Cloud API ($M): [25, 32, 44, 39] -> total = 140
# Edge SDK ($M):           [15, 18, 11, 16] -> total = 60
# Combined restated ($M):  [40, 50, 55, 55] -> grand total = 200
# Q1->Q4 Cloud growth:     (39 - 25) / 25 * 100 = 56.0%
# Q2->Q3 Cloud QoQ growth: (44 - 32) / 32 * 100 = 37.5%
# Operating Margin (%):    [18, 22, 28, 24]
# Weighted Margin (%):     (40*18 + 50*22 + 55*28 + 55*24) / 200 = 4680 / 200 = 23.4%
# Restated Gaps (Cloud-Edge): Q1=10, Q2=14, Q3=33, Q4=23 -> Q3, 33

EXPECTED_KEYS = {
    "cloud_restated_total_m",
    "edge_total_m",
    "cloud_q1_to_q4_growth_pct",
    "cloud_q2_to_q3_qoq_growth_pct",
    "weighted_operating_margin_pct",
    "largest_gap_quarter",
    "largest_gap_m",
}


def verify(artifact: str, **_: Any) -> VerificationResult:
    try:
        data = parse_object(artifact)
    except Exception as exc:
        return VerificationResult(
            verifier="vision_chart_ocr",
            passed=False,
            score=0.0,
            summary=f"Invalid JSON: {exc}",
        )

    def _exact_number(val: Any, target: float) -> bool:
        return type(val) in (int, float) and abs(float(val) - target) <= 1e-6

    checks = {
        "cloud_restated_total_m": _exact_number(data.get("cloud_restated_total_m"), 140.0),
        "edge_total_m": _exact_number(data.get("edge_total_m"), 60.0),
        "cloud_q1_to_q4_growth_pct": _exact_number(data.get("cloud_q1_to_q4_growth_pct"), 56.0),
        "cloud_q2_to_q3_qoq_growth_pct": _exact_number(data.get("cloud_q2_to_q3_qoq_growth_pct"), 37.5),
        "weighted_operating_margin_pct": _exact_number(data.get("weighted_operating_margin_pct"), 23.4),
        "largest_gap_quarter": isinstance(data.get("largest_gap_quarter"), str)
        and data["largest_gap_quarter"].strip().upper() == "Q3",
        "largest_gap_m": _exact_number(data.get("largest_gap_m"), 33.0),
    }
    extras = sorted(data.keys() - EXPECTED_KEYS)
    hits = sum(checks.values())
    denom = len(checks) + len(extras)
    return VerificationResult(
        verifier="vision_chart_ocr",
        passed=all(checks.values()) and not extras,
        score=round(hits / denom, 3),
        summary=f"Chart OCR + Restatement Math: {hits}/{len(checks)} exact metrics matched ({len(extras)} extra keys)",
        details={"checks": checks, "extra_keys": extras, "parsed": data},
    )
