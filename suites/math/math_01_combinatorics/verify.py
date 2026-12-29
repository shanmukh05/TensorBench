from __future__ import annotations

import math
from random import Random
from typing import Any

import sympy as sp

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult


def _mobius_colorings(m: int, k: int) -> int:
    """Exact number of proper k-colorings of the Möbius ladder M_{2m}."""
    if k < 2:
        return 0
    states = [(a, b) for a in range(k) for b in range(k) if a != b]
    n = len(states)
    T = sp.zeros(n, n)
    W = sp.zeros(n, n)
    for i, (a, b) in enumerate(states):
        for j, (c, d) in enumerate(states):
            if a != c and b != d:
                T[i, j] = 1
            if a != d and b != c:
                W[i, j] = 1
    return int((T ** (m - 1) * W).trace())


def _cyclic_compositions(length: int, max_val: int, target_sum: int) -> int:
    """Exact count of sequences (a_1,...,a_L) in {1..M}^L summing to S with a_i != a_{i+1} (mod L)."""
    x = sp.Symbol("x")
    A = sp.Matrix(max_val, max_val, lambda i, j: x ** (j + 1) if i != j else 0)
    tr = sp.expand((A**length).trace())
    return int(sp.Poly(tr, x).coeff_monomial(x**target_sum))


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 601)
    m = rng.choice([5, 6, 7])
    k = 4

    proper = _mobius_colorings(m, k)
    surjective = sum(
        ((-1) ** j) * math.comb(k, j) * _mobius_colorings(m, k - j) for j in range(k)
    )

    length = rng.choice([6, 7])
    max_val = rng.choice([4, 5])
    lo = length + 3
    hi = length * max_val - 3
    mid = (lo + hi) // 2
    target_sum = rng.randint(mid - 2, mid + 2)
    cyclic_cnt = _cyclic_compositions(length, max_val, target_sum)

    prompt = f"""Compute exact integer answers for ALL THREE combinatorial problems below.

**Part A (`proper_colorings`) & Part B (`surjective_colorings`) — Möbius Ladder $M_{{{2 * m}}}$:**
Consider the Möbius ladder graph $M_{{{2 * m}}}$ on ${2 * m}$ labeled vertices $u_0, u_1, \\dots, u_{{{m - 1}}}$ and $v_0, v_1, \\dots, v_{{{m - 1}}}$ with the following ${3 * m}$ undirected edges:
- Rung edges: $(u_i, v_i)$ for every $i \\in \\{{0, 1, \\dots, {m - 1}\\}}$.
- Rail edges: $(u_i, u_{{i+1}})$ and $(v_i, v_{{i+1}})$ for every $i \\in \\{{0, 1, \\dots, {m - 2}\\}}$.
- Two twisted closing edges: $(u_{{{m - 1}}}, v_0)$ and $(v_{{{m - 1}}}, u_0)$.

Each vertex is assigned one of **{k} distinct named colors** $\\{{C_1, C_2, C_3, C_4\\}}$ such that no two adjacent vertices share the same color.
- `proper_colorings`: Total number of valid proper {k}-colorings of $M_{{{2 * m}}}$.
- `surjective_colorings`: Number of valid proper {k}-colorings of $M_{{{2 * m}}}$ in which **all {k} colors appear at least once**.

**Part C (`cyclic_compositions`) — Restricted Cyclic Compositions:**
Count the number of ordered sequences $(a_1, a_2, \\dots, a_{{{length}}})$ such that:
1. Every entry satisfies $a_i \\in \\{{1, 2, \\dots, {max_val}\\}}$.
2. The sum of entries is $a_1 + a_2 + \\dots + a_{{{length}}} = {target_sum}$.
3. No two cyclically adjacent entries are equal: $a_1 \\neq a_2, a_2 \\neq a_3, \\dots, a_{{{length - 1}}} \\neq a_{{{length}}}$, AND $a_{{{length}}} \\neq a_1$.

Return ONLY one JSON object with these exact integer keys:
```json
{{
  "proper_colorings": 0,
  "surjective_colorings": 0,
  "cyclic_compositions": 0
}}
```"""

    expected = {
        "proper_colorings": proper,
        "surjective_colorings": surjective,
        "cyclic_compositions": cyclic_cnt,
    }
    return prompt, {"expected": expected}


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="math_combinatorics", passed=False, score=0.0, summary=str(exc))
    return grade_fields("math_combinatorics", data, expected)
