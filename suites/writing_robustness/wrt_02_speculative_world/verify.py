from __future__ import annotations

import re
from typing import Any

from harness.models_schema import VerificationResult

PART1_HEADER = "## Part 1: Evolutionary & Planetary Analysis"
PART2_HEADER = "## Part 2: Field Biologist's Journal"
MARKERS = [
    "[AXLE-SUPPLY]",
    "[TERRAIN-GEOLOGY]",
    "[EVOLUTIONARY-INTERMEDIATE]",
    "[THERMODYNAMIC-TRADEOFF]",
]
BANNED_CLICHES = [
    "tapestry",
    "symphony",
    "bioluminescent crystal",
    "neon",
    "testament to",
    "delve",
    "whispered secrets",
    "ethereal glow",
    "dance of life",
    "a myriad of",
    "crystalline spires",
]
_ENTRY_RE = re.compile(r"^Entry:\s*\S.+?\|\s*Location:\s*\S.+?\|\s*Conditions:\s*\S.+$", re.MULTILINE)
_FIRST_PERSON_RE = re.compile(r"\b(i|my|me|myself)\b", re.IGNORECASE)
_MEASUREMENT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:m/s|km/h|kph|mph|kg|g|cm|mm|m|km|meters|metres|kpa|pa|bar|°c|c|kelvin|k|deg|degrees|watts|w|joules|j|rpm|%)\b",
    re.IGNORECASE,
)


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text))


def verify(artifact: str, **_: Any) -> VerificationResult:
    if not isinstance(artifact, str) or not artifact.strip():
        return VerificationResult(
            verifier="speculative_world_structure",
            passed=False,
            score=0.0,
            summary="Empty response",
        )

    text = artifact.strip()
    low = text.lower()

    idx1 = text.find(PART1_HEADER)
    idx2 = text.find(PART2_HEADER)
    headers_ok = idx1 != -1 and idx2 != -1 and idx1 < idx2

    part1 = text[idx1 + len(PART1_HEADER) : idx2].strip() if headers_ok else ""
    part2 = text[idx2 + len(PART2_HEADER) :].strip() if headers_ok else ""

    p1_wc = _word_count(part1)
    p2_wc = _word_count(part2)
    p1_len_ok = 230 <= p1_wc <= 430
    p2_len_ok = 230 <= p2_wc <= 430

    # Check all 4 structural markers inside Part 1 and verify each has substantive (>=25 words) content
    marker_positions: list[tuple[int, str]] = []
    for m in MARKERS:
        pos = part1.find(m)
        if pos != -1:
            marker_positions.append((pos, m))
    marker_positions.sort()

    marker_word_counts: dict[str, int] = {}
    for i, (pos, m) in enumerate(marker_positions):
        end = marker_positions[i + 1][0] if i + 1 < len(marker_positions) else len(part1)
        segment = part1[pos + len(m) : end]
        marker_word_counts[m] = _word_count(segment)

    marker_checks = {m: marker_word_counts.get(m, 0) >= 25 for m in MARKERS}

    entry_line_ok = bool(_ENTRY_RE.search(part2))
    first_person_ok = len(_FIRST_PERSON_RE.findall(part2)) >= 3
    measurement_ok = bool(_MEASUREMENT_RE.search(part2))
    found_cliches = [c for c in BANNED_CLICHES if c in low]
    zero_cliches = len(found_cliches) == 0

    checks: dict[str, bool] = {
        "headers_present_and_ordered": headers_ok,
        "part1_word_band": p1_len_ok,
        "part2_word_band": p2_len_ok,
        **{f"marker_{m.strip('[]').lower()}": ok for m, ok in marker_checks.items()},
        "part2_entry_header": entry_line_ok,
        "part2_first_person": first_person_ok,
        "part2_quantitative_measurement": measurement_ok,
        "zero_banned_cliches": zero_cliches,
    }
    hits = sum(checks.values())
    total = len(checks)
    return VerificationResult(
        verifier="speculative_world_structure",
        passed=all(checks.values()),
        score=round(hits / total, 3),
        summary=f"Speculative world structural checks: {hits}/{total} passed (P1={p1_wc}w, P2={p2_wc}w, cliches={len(found_cliches)})",
        details={
            "checks": checks,
            "part1_words": p1_wc,
            "part2_words": p2_wc,
            "marker_word_counts": marker_word_counts,
            "found_cliches": found_cliches,
        },
    )
