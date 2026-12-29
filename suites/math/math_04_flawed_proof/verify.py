from __future__ import annotations

import re
from fractions import Fraction
from random import Random
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from harness.evaluators.structured import parse_object
from harness.models_schema import VerificationResult

_SAFE_LOCALS = {"pi": sp.pi, "sqrt": sp.sqrt, "ln": sp.log, "log": sp.log, "Rational": sp.Rational}
_SAFE_GLOBALS = {
    "__builtins__": {},
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
    "Add": sp.Add,
    "Mul": sp.Mul,
    "Pow": sp.Pow,
    "pi": sp.pi,
    "sqrt": sp.sqrt,
    "log": sp.log,
    "ln": sp.log,
}
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


def _safe_parse_exact(val: Any) -> sp.Expr | None:
    if type(val) is int:
        return sp.Integer(val)
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s or len(s) > 120 or "." in s:
        return None
    s = s.replace("π", "pi").replace("\\pi", "pi").replace("\\ln", "ln").replace("\\log", "log")
    s = s.replace("\\sqrt", "sqrt").replace("\\cdot", "*").replace(" ", "")
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/^()]+", s):
        return None
    try:
        expr = parse_expr(s, local_dict=_SAFE_LOCALS, global_dict=_SAFE_GLOBALS, transformations=_TRANSFORMS)
    except Exception:
        return None
    if expr.free_symbols or expr.has(sp.Float):
        return None
    return expr


def _sym_equal(user_val: Any, target: sp.Expr) -> bool:
    parsed = _safe_parse_exact(user_val)
    if parsed is None:
        return False
    try:
        if sp.simplify(parsed - target) == 0:
            return True
        if sp.simplify(sp.expand_log(parsed - target, force=True)) == 0:
            return True
    except Exception:
        return False
    return False


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 604)
    variant = seed % 4

    if variant == 0:
        # Non-uniform convergence / illegal limit-integral interchange
        c = rng.choice([3, 5, 7, 11, 13])
        k_wit = rng.choice([3, 4, 5])
        true_expr = sp.Integer(c)
        wit_frac = Fraction(c * k_wit * k_wit, (k_wit + 1) * (k_wit + 2))
        wit_expr = sp.Rational(wit_frac.numerator, wit_frac.denominator)

        proof_text = f"""A student submits the following proof that $\\lim_{{n \\to \\infty}} \\int_0^1 {c} n^2 x (1 - x)^n \\,dx = 0$:

- **Step 1:** Let $f_n(x) = {c} n^2 x (1 - x)^n$ for $x \\in [0, 1]$ and $n \\ge 1$. At $x = 0$, $f_n(0) = 0$ for all $n$.
- **Step 2:** For any fixed $x \\in (0, 1]$, we have $0 \\le 1 - x < 1$, so exponential decay $(1 - x)^n$ dominates polynomial growth $n^2$, giving $\\lim_{{n \\to \\infty}} f_n(x) = 0$.
- **Step 3:** Combining Steps 1 and 2, $f_n(x) \\to 0$ pointwise for every $x \\in [0, 1]$.
- **Step 4:** For each fixed $n \\ge 1$, $f_n$ is continuous and bounded on the compact interval $[0, 1]$, so $f_n$ is Riemann-integrable with $\\int_0^1 |f_n(x)|\\,dx < \\infty$.
- **Step 5:** Because $f_n \\to 0$ pointwise on the compact interval $[0, 1]$ and each $f_n$ is continuous and bounded, we may interchange the limit and integral: $\\lim_{{n \\to \\infty}} \\int_0^1 f_n(x)\\,dx = \\int_0^1 \\left(\\lim_{{n \\to \\infty}} f_n(x)\\right) dx$.
- **Step 6:** Substituting the pointwise limit $0$ gives $\\int_0^1 0\\,dx = 0$.
- **Step 7:** Hence $\\lim_{{n \\to \\infty}} \\int_0^1 {c} n^2 x (1 - x)^n \\,dx = 0$."""

        flawed_step = 5
        correct_opt = (
            "Convergence is only pointwise (neither uniform nor dominated by a single L^1 function on [0,1]); "
            "the peaks grow unboundedly as O(n), invalidating limit-integral interchange."
        )
        distractors = [
            "The limit at x = 0 does not exist because 0 * infinity is indeterminate.",
            "For x = 1, (1 - x)^n is undefined for n >= 1.",
            "Riemann integrability fails on [0, 1] because f_n is not monotonic.",
            "The pointwise limit of f_n on (0, 1] is actually +infinity because n^2 diverges.",
            "Step 6 is wrong because the integral of 0 over a compact interval equals its measure 1.",
        ]
        true_q = f"Exact value of $\\lim_{{n \\to \\infty}} \\int_0^1 f_n(x)\\,dx$."
        wit_q = f"Exact reduced fraction value of $\\int_0^1 f_{{{k_wit}}}(x)\\,dx$."

    elif variant == 1:
        # Fubini failure on non-L^1 function
        c = rng.choice([2, 3, 5, 6, 7])
        true_expr = sp.Rational(c, 2) * sp.pi
        wit_expr = -sp.Rational(c, 4) * sp.pi

        proof_text = f"""A student submits the following proof that $I_1 = \\int_0^1 \\left(\\int_0^1 {c} \\frac{{x^2 - y^2}}{{(x^2 + y^2)^2}}\\,dx\\right) dy = 0$:

- **Step 1:** Define $g(x, y) = {c} \\frac{{x^2 - y^2}}{{(x^2 + y^2)^2}}$ on $(0, 1] \\times (0, 1]$.
- **Step 2:** Note the antisymmetry $g(y, x) = -g(x, y)$ for all $(x, y) \\in (0, 1]^2$.
- **Step 3:** For any fixed $y \\in (0, 1]$, $\\frac{{\\partial}}{{\\partial x}}\\left(\\frac{{-{c}x}}{{x^2 + y^2}}\\right) = {c}\\frac{{x^2 - y^2}}{{(x^2 + y^2)^2}}$, so $\\int_0^1 g(x, y)\\,dx = \\frac{{-{c}}}{{1 + y^2}}$.
- **Step 4:** Integrating over $y \\in [0, 1]$ yields $I_1 = \\int_0^1 \\frac{{-{c}}}{{1 + y^2}}\\,dy = -\\frac{{{c}\\pi}}{{4}}$.
- **Step 5:** Because both iterated integrals $I_1 = \\int_0^1 (\\int_0^1 g\\,dx)\\,dy$ and $I_2 = \\int_0^1 (\\int_0^1 g\\,dy)\\,dx$ exist and are finite, Fubini's Theorem guarantees $I_1 = I_2$.
- **Step 6:** By the antisymmetry $g(y, x) = -g(x, y)$ from Step 2, swapping dummy variables gives $I_2 = -I_1$.
- **Step 7:** Combining $I_1 = I_2$ and $I_2 = -I_1$ implies $I_1 = 0$."""

        flawed_step = 5
        correct_opt = (
            "Fubini's Theorem fails because g is not absolutely integrable on (0,1]^2: "
            "the double integral of |g(x,y)| diverges near (0,0)."
        )
        distractors = [
            "Step 3 has the wrong sign: the x-derivative of -x/(x^2+y^2) is (y^2-x^2)/(x^2+y^2)^2.",
            "Step 2 is invalid because swapping x and y changes the orientation of the domain.",
            "Step 4 fails because 1/(1+y^2) is not integrable on [0, 1].",
            "Step 6 is wrong because antisymmetry implies I_2 = I_1 rather than -I_1.",
            "Step 3 is invalid because the Fundamental Theorem of Calculus cannot be applied when y > 0.",
        ]
        true_q = "Exact symbolic value of $I_2 - I_1$ (use `pi`, e.g., `3*pi/2`)."
        wit_q = "Exact symbolic value of the first iterated integral $I_1$ (use `pi`, e.g., `-3*pi/4`)."

    elif variant == 2:
        # Defective (non-diagonalizable) Jordan-conjugated integer matrix
        lam = rng.choice([2, 3])
        k_pow = rng.choice([4, 5])
        P_choices = [
            sp.Matrix([[1, 2], [1, 3]]),
            sp.Matrix([[2, 1], [3, 2]]),
            sp.Matrix([[3, 2], [1, 1]]),
            sp.Matrix([[2, 3], [1, 2]]),
        ]
        P = rng.choice(P_choices)
        J = sp.Matrix([[lam, 1], [0, lam]])
        A = P * J * P.inv()
        Ak = A**k_pow
        assert Ak[0, 1] != 0
        true_expr = sp.Integer(int(Ak[0, 0]))
        wit_expr = sp.Integer(int(Ak[0, 1]))

        proof_text = f"""Let $A = \\begin{{pmatrix}} {A[0,0]} & {A[0,1]} \\\\ {A[1,0]} & {A[1,1]} \\end{{pmatrix}}$. A student submits the following proof that $(A^{{{k_pow}}})_{{1,1}} = {lam**k_pow}$ and $(A^{{{k_pow}}})_{{1,2}} = 0$:

- **Step 1:** Computing directly from the entries of $A$, $\\operatorname{{tr}}(A) = {2 * lam}$ and $\\det(A) = {lam**2}$.
- **Step 2:** Therefore the characteristic polynomial of $A$ is $p(t) = t^2 - {2 * lam}t + {lam**2} = (t - {lam})^2$, which splits completely into linear factors over $\\mathbb{{R}}$ with repeated eigenvalue $\\lambda = {lam}$.
- **Step 3:** Since the characteristic polynomial of $A$ splits completely into linear factors over $\\mathbb{{R}}$, $A$ is diagonalizable over $\\mathbb{{R}}$: there exists an invertible $S$ such that $A = S ({lam} I) S^{{-1}}$.
- **Step 4:** Because ${lam} I$ commutes with every matrix, $S ({lam} I) S^{{-1}} = {lam} I$, hence $A = {lam} I$.
- **Step 5:** Raising both sides to the ${k_pow}$-th power gives $A^{{{k_pow}}} = {lam**k_pow} I$.
- **Step 6:** Reading off the top row yields $(A^{{{k_pow}}})_{{1,1}} = {lam**k_pow}$ and $(A^{{{k_pow}}})_{{1,2}} = 0$."""

        flawed_step = 3
        correct_opt = (
            "Splitting of the characteristic polynomial does not imply diagonalizability; "
            "the geometric multiplicity dim ker(A - lambda*I) is 1, strictly less than algebraic multiplicity 2."
        )
        distractors = [
            "Step 1 miscalculates the determinant: det(A) is actually 0.",
            "Step 2 is wrong because a 2x2 matrix with positive trace cannot have a repeated eigenvalue.",
            "Step 4 is wrong because scalar matrices lambda*I do not commute with arbitrary invertible S.",
            "Step 5 is invalid because matrix powers do not distribute over scalar multiples.",
            "Step 2 fails because the characteristic polynomial is t^2 + tr(A)*t + det(A).",
        ]
        true_q = f"Exact integer value of $(A^{{{k_pow}}})_{{1,1}}$."
        wit_q = f"Exact integer value of $(A^{{{k_pow}}})_{{1,2}}$."

    else:
        # Conditional convergence / Riemann rearrangement fallacy
        c = rng.choice([2, 4, 6])
        p_pos, q_neg, ratio_str = rng.choice([
            (4, 1, "4"),
            (9, 1, "6"),
            (1, 9, "2/3"),
            (9, 4, "3"),
        ])
        # Exact limit = c * (ln(2) + (1/2) * ln(p/q)) = c * ln(2 * sqrt(p/q))
        true_expr = sp.Integer(c) * sp.log(sp.Rational(2) * sp.sqrt(sp.Rational(p_pos, q_neg)))
        true_expr = sp.simplify(true_expr)
        # First block sum: c * (sum_{i=1}^p 1/(2i-1) - sum_{j=1}^q 1/(2j))
        block = sum(Fraction(1, 2 * i - 1) for i in range(1, p_pos + 1)) - sum(
            Fraction(1, 2 * j) for j in range(1, q_neg + 1)
        )
        block *= c
        wit_expr = sp.Rational(block.numerator, block.denominator)

        proof_text = f"""Let $S = \\sum_{{n=1}}^{{\\infty}} \\frac{{(-1)^{{n-1}} \\cdot {c}}}{{n}}$. Define a rearranged series $R$ by taking the terms of $S$ in blocks of **{p_pos} consecutive positive (odd-denominator) terms** followed by **{q_neg} consecutive negative (even-denominator) terms**, repeating indefinitely so that every term of $S$ appears in $R$ exactly once.
A student submits the following proof that $R = {c}\\ln(2)$:

- **Step 1:** For $S$, the magnitudes $\\frac{{{c}}}{{n}}$ decrease strictly monotonically to $0$, so $S$ converges by the Alternating Series Test.
- **Step 2:** From the Maclaurin series $\\ln(1 + x) = \\sum_{{n=1}}^{{\\infty}} \\frac{{(-1)^{{n-1}} x^n}}{{n}}$ at $x = 1$ (valid by Abel's Theorem), $S = {c}\\ln(2)$.
- **Step 3:** Every positive term $\\frac{{{c}}}{{2k-1}}$ and every negative term $-\\frac{{{c}}}{{2k}}$ appears in $R$ exactly once, so $R$ is a bijection (rearrangement) of the terms of $S$.
- **Step 4:** Because $S$ converges and addition is commutative, any bijection (rearrangement) of the terms of a convergent infinite series converges to the same sum, so $R = S$.
- **Step 5:** Substituting Step 2 gives $R = {c}\\ln(2)$."""

        flawed_step = 4
        correct_opt = (
            "Rearrangement invariance requires absolute convergence; S is only conditionally convergent "
            "(sum |a_n| diverges), so changing the ratio of positive to negative terms alters the sum."
        )
        distractors = [
            "Step 1 fails because the Alternating Series Test requires the terms to decay like 1/n^2.",
            "Step 2 fails because the Maclaurin series for ln(1+x) diverges at x = 1.",
            "Step 3 is false because taking unequal block sizes omits infinitely many terms of S.",
            "Step 4 fails only because the rearranged series R diverges to +infinity for all p != q.",
            "Step 1 is wrong because scaling by a constant c > 1 breaks convergence of the alternating harmonic series.",
        ]
        true_q = "Exact symbolic value to which the rearranged series $R$ actually converges (use `ln(...)`, e.g., `2*ln(6)` or `4*ln(2/3)`)."
        wit_q = f"Exact reduced fraction sum of the FIRST block of $R$ (the first {p_pos} positive terms plus the first {q_neg} negative terms)."

    options = [correct_opt] + distractors
    rng.shuffle(options)
    letters = "ABCDEF"
    correct_letter = letters[options.index(correct_opt)]
    options_md = "\n".join(f"  - `{ch}`: {txt}" for ch, txt in zip(letters, options))

    prompt = f"""{proof_text}

Audit the proof rigorously and return these five fields:
1. `is_valid`: JSON boolean (`true` or `false`) indicating whether the proof is mathematically valid.
2. `flawed_step`: Exact integer step number where the **first** invalid mathematical deduction occurs.
3. `violated_condition`: The single letter (`"A"` through `"F"`) matching the exact mathematical reason the proof fails:
{options_md}
4. `true_value`: {true_q} (Exact symbolic ASCII math expression or integer — NO decimal approximations!)
5. `witness_value`: {wit_q} (Exact symbolic ASCII math expression, reduced fraction `"p/q"`, or integer — NO decimal approximations!)

Return ONLY one JSON object with these exact keys:
```json
{{
  "is_valid": false,
  "flawed_step": 0,
  "violated_condition": "A",
  "true_value": "...",
  "witness_value": "..."
}}
```"""

    ctx = {
        "is_valid": False,
        "flawed_step": flawed_step,
        "violated_condition": correct_letter,
        "true_expr": str(true_expr),
        "wit_expr": str(wit_expr),
        "expected": {
            "is_valid": False,
            "flawed_step": flawed_step,
            "violated_condition": correct_letter,
            "true_value": str(true_expr),
            "witness_value": str(wit_expr),
        },
    }
    return prompt, ctx


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    ctx = context if (context and "true_expr" in context) else build_prompt(seed=0)[1]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="math_flawed_proof", passed=False, score=0.0, summary=str(exc))
    expected_keys = {"is_valid", "flawed_step", "violated_condition", "true_value", "witness_value"}
    extras = sorted(set(data.keys()) - expected_keys)

    true_target = _safe_parse_exact(ctx["true_expr"])
    wit_target = _safe_parse_exact(ctx["wit_expr"])
    assert true_target is not None and wit_target is not None

    cond_got = data.get("violated_condition")
    cond_ok = isinstance(cond_got, str) and cond_got.strip().upper() == ctx["violated_condition"]

    checks = {
        "is_valid": data.get("is_valid") is False,
        "flawed_step": type(data.get("flawed_step")) is int and data["flawed_step"] == ctx["flawed_step"],
        "violated_condition": cond_ok,
        "true_value": "true_value" in data and _sym_equal(data["true_value"], true_target),
        "witness_value": "witness_value" in data and _sym_equal(data["witness_value"], wit_target),
    }
    hits = sum(checks.values())
    passed = all(checks.values()) and not extras
    score = round(hits / (5 + len(extras)), 3)
    return VerificationResult(
        verifier="math_flawed_proof",
        passed=passed,
        score=score,
        summary=f"{hits}/5 proof audit checks passed, {len(extras)} unexpected",
        details={"checks": checks, "extra_keys": extras},
    )
