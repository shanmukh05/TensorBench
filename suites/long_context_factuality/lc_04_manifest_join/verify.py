from __future__ import annotations

from random import Random
from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 910)
    containers = rng.sample(range(10000, 99000), 512)
    lots = rng.sample(range(10000, 99000), 1536)
    rows = rng.sample(range(10000, 99000), 6144)
    target = rng.randrange(256)
    decoy_batch = (target + 17) % 256
    batches: list[str] = []
    mapping: list[str] = []
    weights: list[str] = []
    evidence: list[str] = []
    active: dict[str, int] = {}

    for i, container in enumerate(containers):
        if i % 2 == 0:
            batches.append(f"B{i // 2:03d} C{container} C{containers[i + 1]}")
        first = 3 * i
        mapping.append(f"C{container} L{lots[first]} L{lots[first + 1]} L{lots[first + 2]}")
        for j in range(first, first + 3):
            lot = f"L{lots[j]}"
            count = rng.randint(2, 4)
            # Use non-contiguous numeric revisions including >=10 so lexicographic sort ("9" > "10") fails!
            if i // 2 == target and (j - first) == 1:
                revs = sorted(rng.sample([2, 3, 7, 9, 10, 11, 12], count))
                if revs[-1] < 10:
                    revs[-1] = rng.choice([10, 11, 12])
            else:
                revs = sorted(rng.sample([1, 2, 3, 4, 8, 9, 10, 11], count))
            latest_rev = revs[-1]
            for idx_v, version in enumerate(revs, start=1):
                rid = f"R{rows.pop()}"
                state = "void" if (j + idx_v) % 4 == 0 else "active"
                grams = rng.randrange(20, 900)
                weights.append(f"{rid} {lot} {version} {state} {grams}")
                if i // 2 == target and version == latest_rev:
                    evidence.append(rid)
                    if state == "active":
                        active[lot] = grams

    for table in (batches, mapping, weights):
        rng.shuffle(table)

    query = f"B{target:03d}"
    decoy_query = f"B{decoy_batch:03d}"
    prompt = (
        f"""Reconcile batch {query}. Each batch has two containers, each with three lots.
For each lot take the row with the highest numeric revision (e.g. revision 10 > revision 9),
regardless of file order. A latest void excludes that lot entirely. Do not fall back to a prior active row.
Carrier assignments are only valid when explicitly linked to the queried batch in a carrier table;
ignore carrier notes for other batches and return null if absent for {query}.
Return evidence (sorted array of all six latest row IDs, including voids),
active (object mapping active lot IDs to integer grams), total_g (integer sum of active grams)
and carrier (the carrier name, or null if absent).

CARRIER_NOTES
{decoy_query} carrier=VanguardFreight (unrelated batch)
BATCH CONTAINER CONTAINER
"""
        + "\n".join(batches)
        + "\nCONTAINER LOT LOT LOT\n"
        + "\n".join(mapping)
        + """
ROW LOT REVISION STATE GRAMS
"""
        + "\n".join(weights)
        + f"\nEnd of archive. Report only batch {query}."
    )
    expected = {
        "evidence": sorted(evidence),
        "active": active,
        "total_g": sum(active.values()),
        "carrier": None,
    }
    return prompt, {"expected": expected, "prompt_chars": len(prompt)}


def verify(artifact: str, context: dict[str, Any], **_: Any) -> VerificationResult:
    try:
        data = parse_object(artifact)
    except Exception as exc:
        return VerificationResult(verifier="lc_04_manifest_join", passed=False, score=0.0, summary=f"Invalid JSON: {exc}")
    return grade_fields("lc_04_manifest_join", data, context["expected"])
