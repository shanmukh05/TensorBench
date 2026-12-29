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

_SAFE_LOCALS = {
    "pi": sp.pi,
    "sqrt": sp.sqrt,
    "ln": sp.log,
    "log": sp.log,
    "Rational": sp.Rational,
}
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


def _safe_parse_exact(expr_str: Any) -> sp.Expr | None:
    if isinstance(expr_str, (int,)):
        return sp.Integer(expr_str)
    if not isinstance(expr_str, str):
        return None
    s = expr_str.strip()
    if not s or len(s) > 120:
        return None
    # Normalize common LaTeX-ish aliases to ASCII math
    s = s.replace("π", "pi").replace("\\pi", "pi").replace("\\ln", "ln").replace("\\log", "log")
    s = s.replace("\\sqrt", "sqrt").replace("\\cdot", "*").replace(" ", "")
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/^()]+", s):
        return None
    if "." in s:
        return None  # Reject decimal approximations; exact symbolic form required!
    try:
        val = parse_expr(s, local_dict=_SAFE_LOCALS, global_dict=_SAFE_GLOBALS, transformations=_TRANSFORMS)
    except Exception:
        return None
    if val.free_symbols or val.has(sp.Float):
        return None
    return val


def _sym_equal(user_val: Any, target: sp.Expr) -> bool:
    parsed = _safe_parse_exact(user_val)
    if parsed is None:
        return False
    try:
        diff = sp.simplify(parsed - target)
        if diff == 0:
            return True
        # Secondary high-precision numerical check + exact rewrite for log identities
        if sp.simplify(sp.expand_log(parsed - target, force=True)) == 0:
            return True
        if sp.simplify(sp.radsimp(parsed - target)) == 0:
            return True
    except Exception:
        return False
    return False


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 603)

    # Part A: 3D Lagrange maximization of c1*x + c2*y + c3*z on ellipsoid x^2/a^2 + y^2/b^2 + z^2/c^2 = 1
    # intersected with plane n1*x + n2*y + n3*z = d (with |d| < ||n_tilde|| and c_tilde not parallel to n_tilde).
    for _ in range(200):
        a, b, c = rng.choice([(2, 3, 6), (2, 4, 4), (3, 4, 6), (2, 3, 4), (3, 3, 6)])
        c1, c2, c3 = rng.randint(1, 3), rng.randint(-3, 3), rng.randint(1, 3)
        if c2 == 0:
            c2 = 2
        n1, n2, n3 = rng.choice([(1, 1, 1), (1, -1, 1), (2, 1, -1), (1, 2, -1)])
        ct = sp.Matrix([a * c1, b * c2, c * c3])
        nt = sp.Matrix([a * n1, b * n2, c * n3])
        nt_sq = int(nt.dot(nt))
        ct_sq = int(ct.dot(ct))
        dot_cn = int(ct.dot(nt))
        if ct_sq * nt_sq == dot_cn * dot_cn:
            continue
        d_max = int(sp.sqrt(nt_sq - 1))
        d = rng.randint(1, min(5, d_max))
        lagrange_expr = sp.simplify(
            sp.Rational(d * dot_cn, nt_sq)
            + sp.sqrt(sp.Rational(nt_sq - d * d, nt_sq))
            * sp.sqrt(sp.Rational(ct_sq * nt_sq - dot_cn * dot_cn, nt_sq))
        )
        break

    # Part B: Skew lines L1(s) = P1 + s*d1 and L2(t) = P2 + t*d2.
    # Let Q1 in L1 and Q2 in L2 be the unique closest points. Compute exact volume of tetrahedron (P1, P2, Q1, Q2).
    for _ in range(200):
        P1 = sp.Matrix([rng.randint(-2, 3) for _ in range(3)])
        P2 = sp.Matrix([rng.randint(-2, 3) for _ in range(3)])
        d1 = sp.Matrix(rng.choice([(1, 2, -1), (2, -1, 1), (1, -1, 2), (2, 1, -1)]))
        d2 = sp.Matrix(rng.choice([(1, -1, 1), (1, 1, -2), (-1, 2, 1), (2, 1, 1)]))
        cross = d1.cross(d2)
        if cross.dot(cross) == 0:
            continue
        w0 = P1 - P2
        # Closest points satisfy: (P1 + s*d1 - P2 - t*d2) . d1 = 0 and . d2 = 0
        # => (d1.d1)*s - (d1.d2)*t = -(w0.d1)
        # => (d1.d2)*s - (d2.d2)*t = -(w0.d2)
        M = sp.Matrix([[d1.dot(d1), -d1.dot(d2)], [d1.dot(d2), -d2.dot(d2)]])
        rhs = sp.Matrix([-w0.dot(d1), -w0.dot(d2)])
        if M.det() == 0:
            continue
        sol = M.LUsolve(rhs)
        s_star, t_star = sp.Rational(sol[0]), sp.Rational(sol[1])
        if s_star == 0 or t_star == 0:
            continue
        Q1 = P1 + s_star * d1
        Q2 = P2 + t_star * d2
        # Volume of tetrahedron (P1, P2, Q1, Q2) = |det(Q1-P1, P2-P1, Q2-P1)| / 6
        vol = sp.Abs(sp.Matrix.hstack(Q1 - P1, P2 - P1, Q2 - P1).det()) / 6
        if vol > 0:
            vol_frac = Fraction(int(vol.p), int(vol.q))
            break

    # Part C: Feynman improper integral int_0^inf ln((x^2 + A^2)/(x^2 + B^2)) / (x^2 + C^2) dx
    # Exact value = (pi / C) * ln((A + C) / (B + C))
    int_c = rng.choice([2, 3, 4, 5])
    int_b = rng.randint(1, 4)
    ratio_k = rng.choice([2, 3, 4, 5])
    # Choose A so (A + C) / (B + C) == ratio_k => A = ratio_k * (B + C) - C
    int_a = ratio_k * (int_b + int_c) - int_c
    integral_expr = sp.Rational(1, int_c) * sp.pi * sp.log(ratio_k)

    def _lin_str(k1: int, k2: int, k3: int) -> str:
        terms = []
        for coef, var in ((k1, "x"), (k2, "y"), (k3, "z")):
            if coef == 0:
                continue
            sign = "-" if coef < 0 else "+"
            ac = abs(coef)
            mag = var if ac == 1 else f"{ac}{var}"
            if not terms:
                terms.append(f"-{mag}" if coef < 0 else mag)
            else:
                terms.append(f" {sign} {mag}")
        return "".join(terms)

    obj_str = _lin_str(c1, c2, c3)
    pln_str = _lin_str(n1, n2, n3)

    prompt = f"""Compute exact closed-form symbolic answers (NO decimal approximations!) for all three problems below.
Write expressions in standard ASCII math notation using integers, `/`, `*`, `+`, `-`, `sqrt(...)`, `pi`, and `ln(...)` (for example, `3/7 + 2*sqrt(5)/7` or `pi*ln(3)/4`).

1. (`lagrange_max`): Find the **exact maximum value** of the linear objective
   $$f(x, y, z) = {obj_str}$$
   subject to BOTH constraints simultaneously:
   $$\\frac{{x^2}}{{{a**2}}} + \\frac{{y^2}}{{{b**2}}} + \\frac{{z^2}}{{{c**2}}} = 1 \\qquad\\text{{and}}\\qquad {pln_str} = {d}.$$

2. (`tetrahedron_volume`): Consider two skew lines in $\\mathbb{{R}}^3$:
   $$L_1(s) = ({P1[0]}, {P1[1]}, {P1[2]}) + s({d1[0]}, {d1[1]}, {d1[2]}), \\qquad L_2(t) = ({P2[0]}, {P2[1]}, {P2[2]}) + t({d2[0]}, {d2[1]}, {d2[2]}).$$
   Let $P_1 = L_1(0)$, $P_2 = L_2(0)$, and let $Q_1 \\in L_1$ and $Q_2 \\in L_2$ be the unique pair of closest points between $L_1$ and $L_2$.
   Compute the **exact volume** of the tetrahedron with vertices $P_1, P_2, Q_1, Q_2$ as a reduced fraction `"p/q"` (include `"/1"` for integers).

3. (`exact_integral`): Evaluate the exact improper definite integral
   $$I = \\int_{{0}}^{{\\infty}} \\frac{{\\ln\\!\\left(\\dfrac{{x^2 + {int_a**2}}}{{x^2 + {int_b**2}}}\\right)}}{{x^2 + {int_c**2}}}\\,dx.$$

Return ONLY one JSON object with these exact keys:
```json
{{
  "lagrange_max": "exact symbolic expression",
  "tetrahedron_volume": "p/q",
  "exact_integral": "exact symbolic expression"
}}
```"""

    ctx = {
        "lagrange_expr": str(lagrange_expr),
        "tetrahedron_volume": f"{vol_frac.numerator}/{vol_frac.denominator}",
        "integral_expr": str(integral_expr),
        "expected": {
            "lagrange_max": str(lagrange_expr),
            "tetrahedron_volume": f"{vol_frac.numerator}/{vol_frac.denominator}",
            "exact_integral": str(integral_expr),
        },
    }
    return prompt, ctx


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    ctx = context if (context and "lagrange_expr" in context) else build_prompt(seed=0)[1]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="math_geometry", passed=False, score=0.0, summary=str(exc))
    expected_keys = {"lagrange_max", "tetrahedron_volume", "exact_integral"}
    extras = sorted(set(data.keys()) - expected_keys)

    lag_target = _safe_parse_exact(ctx["lagrange_expr"])
    vol_target = _safe_parse_exact(ctx["tetrahedron_volume"])
    int_target = _safe_parse_exact(ctx["integral_expr"])
    assert lag_target is not None and vol_target is not None and int_target is not None

    c_lag = "lagrange_max" in data and _sym_equal(data["lagrange_max"], lag_target)
    c_vol = (
        "tetrahedron_volume" in data
        and isinstance(data["tetrahedron_volume"], str)
        and data["tetrahedron_volume"].strip() == ctx["tetrahedron_volume"]
    )
    c_int = "exact_integral" in data and _sym_equal(data["exact_integral"], int_target)

    checks = {"lagrange_max": c_lag, "tetrahedron_volume": c_vol, "exact_integral": c_int}
    hits = sum(checks.values())
    passed = all(checks.values()) and not extras
    score = round(hits / (3 + len(extras)), 3)
    return VerificationResult(
        verifier="math_geometry",
        passed=passed,
        score=score,
        summary=f"{hits}/3 exact symbolic answers correct, {len(extras)} unexpected",
        details={"checks": checks, "extra_keys": extras},
    )
