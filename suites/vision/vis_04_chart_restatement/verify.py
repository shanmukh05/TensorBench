from __future__ import annotations

from itertools import product
from random import Random
from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 504)
    cloud, edge = [24, 31, 36, 42], [18, 20, 19, 21]
    q, p = rng.sample(range(4), 2)
    move = rng.randrange(3, 9)
    timing = rng.randrange(2, 6)
    cloud[q] -= move
    edge[q] += move
    edge[p] -= timing
    edge[(p + 1) % 4] += timing
    budget = rng.randint(9, 13)
    # Post-correction gap is the exposure. Allocate rebates to minimize squared exposure.
    gaps = [a - b for a, b in zip(cloud, edge)]
    caps = [v // 5 for v in edge]
    feasible = []
    for alloc in product(*(range(limit + 1) for limit in caps)):
        if sum(alloc) != budget or any(x + y > 7 for x, y in zip(alloc, alloc[1:])):
            continue
        penalty = sum((g - x) ** 2 for g, x in zip(gaps, alloc))
        feasible.append((penalty, list(alloc)))
    best, allocation = min(feasible)
    prompt = f"""Read the exact bar labels in the attached revenue chart. All amounts are
integer millions. Restate the two series in this order:
1. In Q{q + 1}, {move} of the reported Cloud API revenue belonged to Edge SDK.
2. Move {timing} of Edge SDK revenue from Q{p + 1} to Q{(p + 1) % 4 + 1} within the displayed year.

Now allocate exactly {budget} in integer Cloud API rebates across Q1 through Q4.
Each quarter's rebate is nonnegative and at most one fifth of its corrected
Edge revenue rounded down. No two consecutive quarters may receive more than
7 combined. Only Q1-Q2, Q2-Q3, Q3-Q4 are consecutive.
Minimize the sum over quarters of (corrected Cloud - rebate - corrected Edge)
squared. Break ties by lexicographically smallest rebate vector in Q1-Q4 order.

Return cloud and edge (corrected, before rebates), rebates (optimal allocation),
penalty (minimum sum of squares), and ties (number of feasible allocations
with that minimum, counting the selected one). The first three fields are
four-integer arrays in Q1-Q4 order. The last two are integers."""
    return prompt, {
        "expected": {
            "cloud": cloud,
            "edge": edge,
            "rebates": allocation,
            "penalty": best,
            "ties": sum(penalty == best for penalty, _ in feasible),
        }
    }


def verify(artifact: str, context: dict[str, Any], **_: Any) -> VerificationResult:
    try:
        data = parse_object(artifact)
    except Exception as exc:
        return VerificationResult(
            verifier="vis_04_chart_restatement",
            passed=False,
            score=0.0,
            summary=f"Invalid JSON: {exc}",
        )
    return grade_fields("vis_04_chart_restatement", data, context["expected"])
