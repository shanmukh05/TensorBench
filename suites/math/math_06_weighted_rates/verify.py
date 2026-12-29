from __future__ import annotations

from fractions import Fraction
from random import Random
from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult


def _fmt(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 606)

    # Generate a 3-stratum (Easy, Medium, Hard) observational dataset where:
    # - System A strictly beats System B in ALL 3 strata (rA_E > rB_E, rA_M > rB_M, rA_H > rB_H)
    # - Yet System B strictly beats System A in the POOLED rate (pooled_B > pooled_A) — 3-stratum Simpson's paradox!
    # - Also rA_E > pooled_B so adding enough Easy jobs to A strictly reverses the pooled ranking!
    for _ in range(500):
        # Stratum success probabilities (clean fractions with denominators dividing attempts)
        a_nE, a_nM, a_nH = rng.choice([(20, 30, 100), (20, 40, 120), (25, 35, 100), (20, 25, 95)])
        b_nE, b_nM, b_nH = rng.choice([(100, 30, 20), (120, 40, 20), (90, 40, 20), (110, 30, 20)])

        a_sE = int(round(a_nE * rng.uniform(0.85, 0.95)))
        b_sE = int(round(b_nE * rng.uniform(0.76, 0.84)))
        a_sM = int(round(a_nM * rng.uniform(0.65, 0.78)))
        b_sM = int(round(b_nM * rng.uniform(0.50, 0.62)))
        a_sH = int(round(a_nH * rng.uniform(0.35, 0.48)))
        b_sH = int(round(b_nH * rng.uniform(0.20, 0.32)))

        rA_E, rB_E = Fraction(a_sE, a_nE), Fraction(b_sE, b_nE)
        rA_M, rB_M = Fraction(a_sM, a_nM), Fraction(b_sM, b_nM)
        rA_H, rB_H = Fraction(a_sH, a_nH), Fraction(b_sH, b_nH)

        if not (rA_E > rB_E and rA_M > rB_M and rA_H > rB_H):
            continue

        sA_tot = a_sE + a_sM + a_sH
        nA_tot = a_nE + a_nM + a_nH
        sB_tot = b_sE + b_sM + b_sH
        nB_tot = b_nE + b_nM + b_nH
        pooled_a = Fraction(sA_tot, nA_tot)
        pooled_b = Fraction(sB_tot, nB_tot)

        if not (pooled_b > pooled_a + Fraction(1, 20) and rA_E > pooled_b):
            continue

        # Target standardized mix (wE, wM, wH) summing to 10 (percentages 10*w%)
        wE, wM, wH = rng.choice([(2, 5, 3), (3, 4, 3), (2, 3, 5), (4, 3, 3), (1, 5, 4)])
        std_a = (wE * rA_E + wM * rA_M + wH * rA_H) / 10
        std_b = (wE * rB_E + wM * rB_M + wH * rB_H) / 10
        assert std_a > std_b

        # Counterfactual mix threshold:
        # Smallest positive integer k of additional Easy jobs given to System A (succeeding at A's exact Easy rate rA_E)
        # such that A's new pooled success rate (sA_tot + k * rA_E) / (nA_tot + k) is STRICTLY GREATER than pooled_b!
        # Solve: sA_tot + k * rA_E > pooled_b * (nA_tot + k)
        #     => k * (rA_E - pooled_b) > pooled_b * nA_tot - sA_tot
        threshold = (pooled_b * nA_tot - sA_tot) / (rA_E - pooled_b)
        min_k = int(threshold) + 1  # Since threshold > 0, floor(threshold) + 1 is strictly > threshold!
        assert Fraction(sA_tot + min_k * rA_E, nA_tot + min_k) > pooled_b
        assert Fraction(sA_tot + (min_k - 1) * rA_E, nA_tot + (min_k - 1)) <= pooled_b
        break
    else:
        raise RuntimeError("Could not generate qualifying 3-stratum Simpson table")

    prompt = f"""Two routing systems (`A` and `B`) processed jobs across three difficulty tiers (`Easy`, `Medium`, `Hard`). Each cell lists `successes / attempts`:

               Easy        Medium      Hard
  System A     {a_sE}/{a_nE}       {a_sM}/{a_nM}       {a_sH}/{a_nH}
  System B     {b_sE}/{b_nE}      {b_sM}/{b_nM}       {b_sH}/{b_nH}

Teams self-selected which routing system to use for each job; there was no randomization and no additional confounding variables were controlled.

Compute the following seven exact fields:
1. `pooled_a`: System A's overall observed pooled success rate as a reduced fraction `"p/q"`.
2. `pooled_b`: System B's overall observed pooled success rate as a reduced fraction `"p/q"`.
3. `std_a`: System A's post-stratified (standardized) success rate for a common target workload mix of **{wE * 10}% Easy, {wM * 10}% Medium, and {wH * 10}% Hard**, as a reduced fraction `"p/q"`.
4. `std_b`: System B's standardized success rate under that same **{wE * 10}% / {wM * 10}% / {wH * 10}%** mix, as a reduced fraction `"p/q"`.
5. `within_all`: `"A"`, `"B"`, or `"neither"` indicating which system has a strictly higher success rate in ALL three strata.
6. `causal_proof`: JSON boolean (`true` or `false`) indicating whether these observational data alone prove that switching all jobs to the within-stratum winner would causally improve overall success.
7. `min_extra_easy_for_a`: Holding System A's exact Easy-stratum success rate $r_{{A,\\text{{Easy}}}} = {a_sE}/{a_nE}$ constant (allowing fractional expected successes $k \\cdot r_{{A,\\text{{Easy}}}}$), what is the **smallest positive integer $k$** of additional Easy jobs routed to System A that would raise A's overall pooled success rate **strictly above** System B's current observed pooled rate (`pooled_b`)?

Return ONLY one JSON object with these exact keys (include `"/1"` for integer fractions):
```json
{{
  "pooled_a": "p/q",
  "pooled_b": "p/q",
  "std_a": "p/q",
  "std_b": "p/q",
  "within_all": "A | B | neither",
  "causal_proof": false,
  "min_extra_easy_for_a": 0
}}
```"""

    expected = {
        "pooled_a": _fmt(pooled_a),
        "pooled_b": _fmt(pooled_b),
        "std_a": _fmt(std_a),
        "std_b": _fmt(std_b),
        "within_all": "A",
        "causal_proof": False,
        "min_extra_easy_for_a": min_k,
    }
    return prompt, {"expected": expected}


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="math_weighted_rates", passed=False, score=0.0, summary=str(exc))
    return grade_fields("math_weighted_rates", data, expected)
