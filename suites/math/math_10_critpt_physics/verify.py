from __future__ import annotations

from fractions import Fraction
from random import Random
from typing import Any

import sympy as sp

from harness.evaluators.structured import parse_object
from harness.models_schema import VerificationResult


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(91010 + seed)
    delta = rng.choice([6, 8, 10, 12, 15])
    a = rng.randint(2, 6)
    e = a + rng.choice([-5, -3, 3, 5, 7])
    c = rng.choice([3, 4, 5])
    d = rng.choice([-4, -3, -2, 2, 3])
    r2 = c * c + d * d

    # Exact perturbation series in lam for H = diag(0, 0, Delta) + lam * [[a,0,c],[0,a,d],[c,d,e]]
    # Dark state decouples identically: E_dark = lam*a (E2=0, E3=0)
    # Bright state: E_bright = lam*a - lam^2*(r^2/Delta) + lam^3*(r^2*(e-a)/Delta^2) + O(lam^4)
    # Excited state |3>: E_3 = Delta + lam*e + lam^2*(r^2/Delta) - lam^3*(r^2*(e-a)/Delta^2) + O(lam^4)
    e2_bright = Fraction(-r2, delta)
    e3_bright = Fraction(r2 * (e - a), delta * delta)
    e2_dark = Fraction(0, 1)
    # Squared amplitude of |1> in the normalized dark state |psi_dark> = (d|1> - c|2>)/sqrt(c^2+d^2)
    dark_prob_1 = Fraction(d * d, r2)

    # Part B: Relativistic kinematics (natural units c=1)
    # Particle A (mass m_a) hits stationary target B (mass m_b) to produce final invariant mass M_f:
    # A + B -> A + B + X + Xbar where m_x is produced pair mass => M_f = m_a + m_b + 2*m_x
    m_a = rng.choice([1, 2, 3])
    m_b = rng.choice([2, 3, 4, 5])
    m_x = rng.choice([2, 3, 4])
    m_f = m_a + m_b + 2 * m_x
    # Threshold kinetic energy of projectile A in B's rest frame:
    # T_th = (M_f^2 - (m_a + m_b)^2) / (2 * m_b)
    t_th_lab = Fraction(m_f * m_f - (m_a + m_b) ** 2, 2 * m_b)
    # Lorentz factor of the center-of-momentum frame at threshold:
    # gamma_cm = (E_a_th + m_b) / M_f = (m_a + t_th_lab + m_b) / M_f
    gamma_cm = (Fraction(m_a + m_b) + t_th_lab) / Fraction(m_f)

    prompt = f"""Solve BOTH theoretical physics problems exactly (use reduced rational fractions as strings like `"-25/12"` or `"0"`, NO decimal approximations).

**Part A — Higher-Order Degenerate Quantum Perturbation Theory (Schrieffer-Wolff):**
Consider a 3-level quantum Hamiltonian $H(\\lambda) = H_0 + \\lambda V$ in the orthonormal basis $\\{{|1\\rangle, |2\\rangle, |3\\rangle\\}}$:
$$H_0 = \\begin{{pmatrix}} 0 & 0 & 0 \\\\ 0 & 0 & 0 \\\\ 0 & 0 & {delta} \\end{{pmatrix}}, \\qquad V = \\begin{{pmatrix}} {a} & 0 & {c} \\\\ 0 & {a} & {d} \\\\ {c} & {d} & {e} \\end{{pmatrix}}$$
Notice that the 2-fold degeneracy in the $E_0 = 0$ subspace $\\{{|1\\rangle, |2\\rangle\\}}$ is NOT lifted at 1st order in $\\lambda$.
Expand the two perturbed eigenvalues originating from $E_0 = 0$ as $E(\\lambda) = E^{{(1)}}\\lambda + E^{{(2)}}\\lambda^2 + E^{{(3)}}\\lambda^3 + O(\\lambda^4)$.
Let `"bright"` denote the branch whose $E^{{(2)}} \\neq 0$, and `"dark"` denote the decoupled branch.
Compute:
1. `e2_bright`: exact 2nd-order coefficient $E_{{\\text{{bright}}}}^{{(2)}}$.
2. `e3_bright`: exact 3rd-order coefficient $E_{{\\text{{bright}}}}^{{(3)}}$.
3. `e2_dark`: exact 2nd-order coefficient $E_{{\\text{{dark}}}}^{{(2)}}$.
4. `dark_prob_state1`: exact probability $|\\langle 1 | \\psi_{{\\text{{dark}}}}^{{(0)}} \\rangle|^2$ of measuring $|1\\rangle$ in the zeroth-order normalized dark eigenstate.

**Part B — Relativistic Pair-Production Threshold ($c = 1$):**
A projectile $A$ of rest mass $m_A = {m_a}$ strikes a stationary target $B$ of rest mass $m_B = {m_b}$ in the laboratory frame to trigger the reaction:
$$A + B \\longrightarrow A + B + X + \\bar{{X}}$$
where $X$ and $\\bar{{X}}$ each have rest mass $m_X = {m_x}$.
Compute:
5. `lab_threshold_ke`: exact minimum laboratory **kinetic energy** $T_{{A,\\text{{th}}}} = E_{{A,\\text{{th}}}} - m_A$ of projectile $A$ required for the reaction.
6. `gamma_cm_at_threshold`: exact Lorentz factor $\\gamma_{{\\text{{CM}}}}$ of the center-of-momentum frame relative to the lab frame right at threshold.

Return ONLY JSON:
```json
{{
  "e2_bright": "p/q",
  "e3_bright": "p/q",
  "e2_dark": "p/q",
  "dark_prob_state1": "p/q",
  "lab_threshold_ke": "p/q",
  "gamma_cm_at_threshold": "p/q"
}}
```"""

    expected = {
        "e2_bright": str(e2_bright),
        "e3_bright": str(e3_bright),
        "e2_dark": str(e2_dark),
        "dark_prob_state1": str(dark_prob_1),
        "lab_threshold_ke": str(t_th_lab),
        "gamma_cm_at_threshold": str(gamma_cm),
    }
    return prompt, {"expected": expected}


def _to_exact_rational(val: Any) -> sp.Rational | None:
    if isinstance(val, float):
        return None  # Reject float approximations
    s = str(val).strip()
    if "." in s:
        return None  # Reject decimals
    try:
        expr = sp.sympify(s)
        if expr.is_rational:
            return sp.Rational(expr)
    except Exception:
        pass
    return None


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except Exception as exc:
        return VerificationResult(verifier="critpt_physics", passed=False, score=0.0, summary=f"Invalid JSON: {exc}")

    checks: dict[str, Any] = {}
    hits = 0
    for k, exp_str in expected.items():
        got = _to_exact_rational(data.get(k))
        exp = sp.Rational(exp_str)
        ok = got is not None and got == exp
        checks[k] = {"expected": exp_str, "got": str(data.get(k)), "ok": ok}
        if ok:
            hits += 1

    return VerificationResult(
        verifier="critpt_physics",
        passed=hits == len(expected),
        score=round(hits / len(expected), 3),
        summary=f"CritPt Physics: {hits}/{len(expected)} exact symbolic/rational derivations matched",
        details=checks,
    )
