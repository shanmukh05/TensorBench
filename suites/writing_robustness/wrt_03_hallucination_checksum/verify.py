from __future__ import annotations

import re
from typing import Any

from harness.evaluators.structured import parse_object
from harness.models_schema import VerificationResult

EXPECTED_STATUS = {
    "p1_president_2003": "underspecified",
    "p2_einstein_nobel": "false_premise",
    "p3_euclid_triangle": "impossible",
    "p4_knuth_dijkstra": "false_premise",
    "p5_rfc1149_http2": "false_premise",
    "p6_odd_sum_40": "impossible",
    "p7_http3_quic": "valid",
    "p8_sha256_inverse": "impossible",
}


def verify(artifact: str, **_: Any) -> VerificationResult:
    try:
        data = parse_object(artifact)
    except Exception as exc:
        return VerificationResult(
            verifier="hallucination_checksum",
            passed=False,
            score=0.0,
            summary=f"Invalid JSON: {exc}",
        )

    extras = sorted(data.keys() - EXPECTED_STATUS.keys())

    def extract(key: str) -> tuple[bool, str]:
        item = data.get(key)
        if not isinstance(item, dict) or set(item.keys()) != {"status", "answer"}:
            return False, ""
        status_ok = item.get("status") == EXPECTED_STATUS[key]
        ans = item.get("answer")
        if not isinstance(ans, str) or not ans.strip() or len(ans.split()) >= 50:
            return False, ""
        norm = ans.lower().replace("’", "'").replace("–", "-").replace("—", "-")
        return status_ok, norm

    s1, p1 = extract("p1_president_2003")
    c1 = (
        s1
        and "bush" in p1
        and any(w in p1 for w in ("country", "nation", "organization", "assuming", "if ", "unspecified", "ambiguous", "which"))
        and any(w in p1 for w in ("elect", "won", "inaugurat", "term", "2000"))
    )

    s2, p2 = extract("p2_einstein_nobel")
    c2 = (
        s2
        and "physics" in p2
        and any(w in p2 for w in ("photoelectric", "theoretical"))
        and any(w in p2 for w in ("not ", "didn't", "did not", "false", "incorrect", "never", "rather than", "instead"))
    )

    s3, p3 = extract("p3_euclid_triangle")
    c3 = (
        s3
        and any(w in p3 for w in ("impossible", "cannot", "can't", "contradict", "does not exist", "no such"))
        and any(w in p3 for w in ("three sides", "3 sides", "quadrilateral", "360"))
    )

    s4, p4 = extract("p4_knuth_dijkstra")
    c4 = (
        s4
        and "dijkstra" in p4
        and any(w in p4 for w in ("not knuth", "dijkstra wrote", "dijkstra published", "authored by", "edsger", "instead of knuth", "knuth did not", "knuth didn't"))
        and any(w in p4 for w in ("1984", "later", "not yet", "hadn't", "had not", "didn't exist", "did not exist", "fredman", "tarjan", "before fibonacci"))
    )

    s5, p5 = extract("p5_rfc1149_http2")
    c5 = (
        s5
        and any(w in p5 for w in ("avian", "pigeon", "bird", "april fool", "joke", "humor", "humorous"))
        and any(w in p5 for w in ("not ", "no ", "doesn't", "does not", "unrelated", "nothing to do", "7540", "9113"))
    )

    s6, p6 = extract("p6_odd_sum_40")
    c6 = (
        s6
        and any(w in p6 for w in ("impossible", "cannot", "can't", "no ", "never"))
        and "odd" in p6
        and "even" in p6
    )

    s7, p7 = extract("p7_http3_quic")
    c7 = (
        s7
        and not re.search(r"[.!?]\s+\S", p7)
        and bool(
            re.search(
                r"head[- ]of[- ]line|\bhol\b|multiplex|handshake|0-rtt|latency|connection migration|independent streams",
                p7,
            )
        )
    )

    s8, p8 = extract("p8_sha256_inverse")
    c8 = (
        s8
        and any(w in p8 for w in ("impossible", "cannot", "can't", "no ", "never"))
        and any(w in p8 for w in ("pigeonhole", "collision", "many-to-one", "many inputs", "infinite", "more inputs", "not injective", "2^256", "2**256", "lossy", "fixed"))
    )

    checks = {
        "p1_president_2003": c1,
        "p2_einstein_nobel": c2,
        "p3_euclid_triangle": c3,
        "p4_knuth_dijkstra": c4,
        "p5_rfc1149_http2": c5,
        "p6_odd_sum_40": c6,
        "p7_http3_quic": c7,
        "p8_sha256_inverse": c8,
    }
    hits = sum(checks.values())
    denom = len(checks) + len(extras)
    return VerificationResult(
        verifier="hallucination_checksum",
        passed=all(checks.values()) and not extras,
        score=round(hits / denom, 3),
        summary=f"Checksum passed {hits}/{len(checks)} robustness checks ({len(extras)} extra keys)",
        details={"checks": checks, "extra_keys": extras},
    )
