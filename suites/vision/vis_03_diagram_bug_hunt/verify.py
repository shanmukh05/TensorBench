from __future__ import annotations

from typing import Any

from harness.evaluators.structured import parse_object
from harness.models_schema import VerificationResult

EXPECTED_KEYS = {
    "unauthenticated_route",
    "cycle_services",
    "dual_write_service",
    "orphaned_node",
    "unthrottled_webhook_route",
}


def verify(artifact: str, **_: Any) -> VerificationResult:
    try:
        data = parse_object(artifact)
    except Exception as exc:
        return VerificationResult(
            verifier="vision_diagram_bugs",
            passed=False,
            score=0.0,
            summary=f"Invalid JSON: {exc}",
        )

    ok_route = data.get("unauthenticated_route") == "/internal/refund-override"
    cycle = data.get("cycle_services")
    ok_cycle = (
        isinstance(cycle, list)
        and len(cycle) == 2
        and all(isinstance(x, str) for x in cycle)
        and set(cycle) == {"OrderSvc", "PaymentSvc"}
    )
    ok_dual = data.get("dual_write_service") == "OrderSvc"
    ok_orphan = data.get("orphaned_node") == "DeadLetterWorker"
    ok_webhook = data.get("unthrottled_webhook_route") == "/webhooks/partner"

    checks = {
        "unauthenticated_route": ok_route,
        "cycle_services": ok_cycle,
        "dual_write_service": ok_dual,
        "orphaned_node": ok_orphan,
        "unthrottled_webhook_route": ok_webhook,
    }
    extras = sorted(data.keys() - EXPECTED_KEYS)
    hits = sum(checks.values())
    denom = len(checks) + len(extras)
    return VerificationResult(
        verifier="vision_diagram_bugs",
        passed=all(checks.values()) and not extras,
        score=round(hits / denom, 3),
        summary=f"Diagram bug hunt: identified {hits}/{len(checks)} structural/security defects ({len(extras)} extra keys)",
        details={"checks": checks, "extra_keys": extras, "parsed": data},
    )
