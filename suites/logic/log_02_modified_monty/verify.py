from __future__ import annotations

from fractions import Fraction
from random import Random
from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult


def _fmt(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 202)
    # 7 doors: Door 1 (initial pick), Left Wing {2,3,4}, Right Wing {5,6,7}
    # Non-uniform prior weights: w1 for Door 1, wL for each door in {2,3,4}, wR for each door in {5,6,7}
    w1 = rng.randint(2, 5)
    wL = rng.randint(1, 4)
    wR = rng.randint(1, 4)
    while w1 == wL == wR:
        wR = rng.randint(1, 5)

    # Biased Stage 2A host weights: alpha for Left Wing {3,4}, beta for Right Wing {6,7}
    alpha = rng.randint(2, 5)
    beta = rng.randint(1, 4)
    while alpha == beta:
        beta = rng.randint(1, 5)

    # Asymmetric payoffs (switching fees differ by wing)
    pay_stay = rng.choice([90, 100, 110, 120])
    pay_left = rng.choice([75, 80, 85, 95])
    pay_right = rng.choice([85, 90, 95, 105])

    total_w = w1 + 3 * wL + 3 * wR
    prior = {
        1: Fraction(w1, total_w),
        2: Fraction(wL, total_w),
        3: Fraction(wL, total_w),
        4: Fraction(wL, total_w),
        5: Fraction(wR, total_w),
        6: Fraction(wR, total_w),
        7: Fraction(wR, total_w),
    }

    # Stage 1 (Knowledgeable Wing-Balanced Host):
    # Always opens 1 empty door uniformly from Left Wing {2,3,4} AND 1 empty door uniformly from Right Wing {5,6,7}.
    # Observed Stage 1 reveal: Door 2 and Door 5 are opened (both empty).
    like_s1: dict[int, Fraction] = {}
    for d in range(1, 8):
        if d in (2, 5):
            like_s1[d] = Fraction(0)
        elif d == 1:
            like_s1[d] = Fraction(1, 3) * Fraction(1, 3)
        elif d in (3, 4):
            like_s1[d] = Fraction(1, 2) * Fraction(1, 3)
        else:  # d in (6, 7)
            like_s1[d] = Fraction(1, 3) * Fraction(1, 2)

    # Scenario A — Stage 2A (Biased Knowledgeable Host):
    # From remaining unchosen closed doors {3, 4, 6, 7}, opens 1 empty door with weight alpha for Left {3,4}, beta for Right {6,7}.
    # Observed Stage 2A reveal: Door 3 is opened (empty).
    like_s2a: dict[int, Fraction] = {}
    for d in range(1, 8):
        if d in (2, 5, 3):
            like_s2a[d] = Fraction(0)
        else:
            rem_empty = [x for x in (3, 4, 6, 7) if x != d]
            w_sum = sum(alpha if x in (3, 4) else beta for x in rem_empty)
            like_s2a[d] = Fraction(alpha, w_sum)

    unnorm_a = {d: prior[d] * like_s1[d] * like_s2a[d] for d in (1, 4, 6, 7)}
    norm_a = sum(unnorm_a.values())
    post_a = {d: unnorm_a[d] / norm_a for d in (1, 4, 6, 7)}

    # Scenario B — Stage 2B (Ignorant Intern):
    # Same Stage 1 ({2, 5} opened by knowledgeable wing-balanced host).
    # In Stage 2B, an ignorant intern picks 1 door uniformly from {3, 4, 6, 7} and by chance opens Door 3 (empty).
    like_s2b = {d: Fraction(1, 4) if d in (1, 4, 6, 7) else Fraction(0) for d in range(1, 8)}
    unnorm_b = {d: prior[d] * like_s1[d] * like_s2b[d] for d in (1, 4, 6, 7)}
    norm_b = sum(unnorm_b.values())
    post_b = {d: unnorm_b[d] / norm_b for d in (1, 4, 6, 7)}

    # Optimal expected payoff in Scenario A across choices {Door 1, Door 4, Door 6 (or 7)}
    ev_stay = post_a[1] * pay_stay
    ev_left = post_a[4] * pay_left
    ev_right = post_a[6] * pay_right
    assert post_a[6] == post_a[7]
    opt_ev_a = max(ev_stay, ev_left, ev_right)

    prompt = f"""There are 7 closed doors labeled 1 through 7. Exactly one door hides a single prize; the other 6 are empty.
The doors are partitioned into:
- Initial pick: Door 1 (prior weight {w1})
- Left Wing: Doors 2, 3, 4 (each has prior weight {wL})
- Right Wing: Doors 5, 6, 7 (each has prior weight {wR})
(Total prior weight is {total_w}, so each door's prior probability equals its weight divided by {total_w}.)

You initially pick Door 1.

**Stage 1 (Knowledgeable Wing-Balanced Host):**
The host knows where the prize is and ALWAYS opens exactly 1 empty door from the Left Wing {{2, 3, 4}} (uniformly at random among empty doors in that wing) AND 1 empty door from the Right Wing {{5, 6, 7}} (uniformly at random among empty doors in that wing).
In Stage 1, the host opens **Door 2** and **Door 5** (both empty). Doors {{1, 3, 4, 6, 7}} remain closed.

Now compare two independent continuations for Stage 2:

**Scenario A (Biased Knowledgeable Host in Stage 2):**
Keeping your pick on Door 1 for now, the knowledgeable host opens 1 MORE empty door from the remaining unchosen doors {{3, 4, 6, 7}}. Among the empty doors available in {{3, 4, 6, 7}}, each empty Left-Wing door is chosen with relative weight {alpha} and each empty Right-Wing door is chosen with relative weight {beta}.
The host opens **Door 3** (empty). Doors {{1, 4, 6, 7}} remain closed.
Compute:
- `a_stay`: Exact posterior probability that the prize is behind Door 1.
- `a_switch_left`: Exact posterior probability that the prize is behind Door 4.
- `a_switch_right`: Exact posterior probability that the prize is behind Door 6.
- `a_opt_ev`: In Scenario A after seeing {{2, 5}} then {{3}}, you must choose one closed door to keep: winning on Door 1 pays ${pay_stay}, winning on a Left-Wing door (Door 4) pays ${pay_left}, and winning on a Right-Wing door (Door 6 or 7) pays ${pay_right} (losing pays $0). Compute the maximum achievable expected payoff in dollars.

**Scenario B (Ignorant Intern in Stage 2):**
Starting from the exact same Stage 1 outcome (host opened Doors 2 and 5), instead of the knowledgeable host, an IGNORANT intern (who does not know the prize location) picks 1 door uniformly at random from {{3, 4, 6, 7}} and opens it. By chance, the intern opens **Door 3** and it turns out to be empty!
Compute:
- `b_stay`: Exact posterior probability that the prize is behind Door 1 given Stage 1 opened {{2, 5}} and the ignorant intern opened empty Door 3.
- `b_switch_left`: Exact posterior probability that the prize is behind Door 4 under Scenario B.

Return ONLY one JSON object with exact reduced fraction strings in `"p/q"` form (include `"/1"` for integers):
```json
{{
  "a_stay": "p/q",
  "a_switch_left": "p/q",
  "a_switch_right": "p/q",
  "a_opt_ev": "p/q",
  "b_stay": "p/q",
  "b_switch_left": "p/q"
}}
```"""

    expected = {
        "a_stay": _fmt(post_a[1]),
        "a_switch_left": _fmt(post_a[4]),
        "a_switch_right": _fmt(post_a[6]),
        "a_opt_ev": _fmt(opt_ev_a),
        "b_stay": _fmt(post_b[1]),
        "b_switch_left": _fmt(post_b[4]),
    }
    return prompt, {"expected": expected}


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="modified_monty", passed=False, score=0.0, summary=str(exc))
    return grade_fields("modified_monty", data, expected)
