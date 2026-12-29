from __future__ import annotations

import math
from random import Random
from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult


def _v_p(n: int, p: int) -> int:
    c = 0
    while n > 0 and n % p == 0:
        n //= p
        c += 1
    return c


def _kummer(n: int, k: int, p: int) -> int:
    x, y = k, n - k
    carry = total = 0
    while x > 0 or y > 0:
        s = (x % p) + (y % p) + carry
        carry = s // p
        total += carry
        x //= p
        y //= p
    return total


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 605)

    # Part A: Cubic roots mod M = 2^3 * 3^3 * 5^2 * 7 = 37800 with guaranteed singular root mod 3!
    # f(x) = x^3 + u*x + v; f'(x) = 3x^2 + u == u (mod 3).
    # Picking u divisible by 3 guarantees f'(r) == 0 (mod 3) for EVERY root mod 3 (singular Hensel trap!).
    M = 8 * 27 * 25 * 7  # 37800
    for _ in range(300):
        u = rng.choice([-12, -9, -6, -3, 3, 6, 9, 12])
        v = rng.randint(-30, 30)
        if v == 0:
            continue
        r8 = sum(1 for x in range(8) if (x**3 + u * x + v) % 8 == 0)
        r27 = sum(1 for x in range(27) if (x**3 + u * x + v) % 27 == 0)
        r25 = sum(1 for x in range(25) if (x**3 + u * x + v) % 25 == 0)
        r7 = sum(1 for x in range(7) if (x**3 + u * x + v) % 7 == 0)
        total_roots = r8 * r27 * r25 * r7
        # Ensure nontrivial singular lift mod 27 (r27 >= 3) and nontrivial roots overall
        if r27 >= 3 and r8 >= 1 and r25 >= 1 and r7 >= 1 and 6 <= total_roots <= 162:
            break
    else:
        raise RuntimeError("Could not find qualifying singular cubic congruence")

    # Independent brute-force check over all M = 37800 residues!
    bf_roots = sum(1 for x in range(M) if (x**3 + u * x + v) % M == 0)
    assert bf_roots == total_roots

    # Part B: 4-way weighted binomial multisection mod 100,000
    N = rng.randint(83, 118)
    rem = rng.choice([0, 1, 2, 3])
    multisection = sum(k * k * math.comb(N, k) for k in range(rem, N + 1, 4)) % 100000

    # Part C: p = 2 Lifting The Exponent Lemma (a, b odd; n large even; ensure v_2(a+b) >= 3 so naive odd-prime LTE fails!)
    for _ in range(200):
        b_lte = rng.choice([3, 5, 7, 9, 11, 13, 15, 17])
        # Pick a_lte = -b_lte + 8 * m so v_2(a + b) >= 3 and a > b > 0, a odd
        k_mult = rng.randint(3, 11)
        a_lte = 8 * k_mult - b_lte
        if a_lte <= b_lte or a_lte % 2 == 0:
            continue
        e_pow = rng.randint(7, 13)
        odd_fac = rng.choice([3, 5, 7, 9, 11, 13, 15])
        n_lte = (1 << e_pow) * odd_fac
        v2_minus = _v_p(a_lte - b_lte, 2)
        v2_plus = _v_p(a_lte + b_lte, 2)
        if v2_plus >= 3 and v2_minus >= 1:
            lte_ans = v2_minus + v2_plus + e_pow - 1
            break
    else:
        raise RuntimeError("Could not construct p=2 LTE instance")

    # Cross-check LTE on a smaller exponent with identical v_2(n) (e.g., 2^4 * odd_fac):
    check_e = 4
    check_n = (1 << check_e) * odd_fac
    assert _v_p(a_lte**check_n - b_lte**check_n, 2) == v2_minus + v2_plus + check_e - 1

    # Part D: Base-3 Kummer binomial valuation v_3(C(A, B))
    A_kum = rng.randint(5000, 16000)
    B_kum = rng.randint(1500, A_kum - 1500)
    kummer_ans = _kummer(A_kum, B_kum, 3)

    def _poly_str(u_c: int, v_c: int) -> str:
        s = "x^3"
        s += f" + {u_c}x" if u_c > 0 else f" - {-u_c}x"
        s += f" + {v_c}" if v_c > 0 else f" - {-v_c}"
        return s

    prompt = f"""Compute exact integer answers for ALL FOUR number-theory problems below.

**Part A (`modular_roots`):**
Find the exact number of integers $x \\in \\{{0, 1, \\dots, {M - 1}\\}}$ satisfying the cubic congruence
$${_poly_str(u, v)} \\equiv 0 \\pmod{{{M}}}.$$
(Hint: factor ${M} = 2^3 \\cdot 3^3 \\cdot 5^2 \\cdot 7$ carefully and watch for singular roots when lifting modulo powers of $3$!)

**Part B (`multisection_mod_100000`):**
Find the exact remainder in $\\{{0, 1, \\dots, 99999\\}}$ when
$$S = \\sum_{{\\substack{{0 \\le k \\le {N} \\\\ k \\equiv {rem} \\pmod{{4}}}}}} k^2 \\binom{{{N}}}{{k}}$$
is divided by $100{{,}}000$.

**Part C (`lte_v2`):**
Find the exact 2-adic valuation $v_2\\!\\left({a_lte}^{{{n_lte}}} - {b_lte}^{{{n_lte}}}\\right)$ (the largest integer $e$ such that $2^e$ divides ${a_lte}^{{{n_lte}}} - {b_lte}^{{{n_lte}}}$).

**Part D (`kummer_v3`):**
Find the exact 3-adic valuation $v_3\\!\\left(\\binom{{{A_kum}}}{{{B_kum}}}\\right)$ (the largest integer $e$ such that $3^e$ divides $\\binom{{{A_kum}}}{{{B_kum}}}$).

Return ONLY one JSON object with these exact integer keys:
```json
{{
  "modular_roots": 0,
  "multisection_mod_100000": 0,
  "lte_v2": 0,
  "kummer_v3": 0
}}
```"""

    expected = {
        "modular_roots": total_roots,
        "multisection_mod_100000": multisection,
        "lte_v2": lte_ans,
        "kummer_v3": kummer_ans,
    }
    return prompt, {"expected": expected}


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="frontier_math", passed=False, score=0.0, summary=str(exc))
    return grade_fields("frontier_math", data, expected)
