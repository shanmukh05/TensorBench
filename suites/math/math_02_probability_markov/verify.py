from __future__ import annotations

from fractions import Fraction
from random import Random
from typing import Any

import sympy as sp

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult


def _fmt(val: sp.Rational) -> str:
    f = Fraction(int(val.p), int(val.q))
    return f"{f.numerator}/{f.denominator}"


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 602)
    # 4 transient states A, B, C, D + 2 absorbing states W (win) and L (loss).
    # Include a self-loop on state B (index 1) to catch dropped (1 - p_ii) terms!
    template = [
        [0, 1, 1, 0, 0, 0],  # A -> B, C
        [1, 1, 0, 1, 1, 0],  # B -> A, B (self-loop!), D, W
        [1, 0, 0, 1, 0, 1],  # C -> A, D, L
        [0, 1, 1, 0, 1, 1],  # D -> B, C, W, L
    ]
    rows = [
        [rng.randint(1, 3) if v else 0 for v in row]
        for row in template
    ]
    step_rewards = [rng.randint(1, 5) for _ in range(4)]
    bonus_w = rng.randint(8, 16)
    bonus_l = -rng.randint(2, 8)

    P = sp.Matrix([[sp.Rational(x, sum(row)) for x in row] for row in rows])
    Q = P[:, :4]
    p_w = P[:, 4]
    p_l = P[:, 5]
    N = (sp.eye(4) - Q).inv()

    # 1) Hitting probability h_i = P_i(hit W)
    h = N * p_w
    p_win_A = sp.Rational(h[0])

    # 2) Unconditional expected total reward starting from A:
    #    E[sum_{t=0}^{tau-1} r_{X_t}] + bonus_w * h + bonus_l * (1 - h)
    r_vec = sp.Matrix(step_rewards)
    uncond_step_rew = N * r_vec
    exp_reward_A = sp.Rational(uncond_step_rew[0] + bonus_w * h[0] + bonus_l * (1 - h[0]))

    # 3) Conditional expected total reward GIVEN absorption in W:
    #    Let u_i = E_i[ (sum r_{X_t}) * 1_{hit W} ] => (I - Q) u = r * h (elementwise)
    rh_vec = sp.Matrix([step_rewards[i] * h[i] for i in range(4)])
    u = N * rh_vec
    exp_reward_given_win_A = sp.Rational(u[0] / h[0] + bonus_w)

    # Independent cross-check via Doob h-transform!
    Q_tilde = sp.Matrix(4, 4, lambda i, j: Q[i, j] * h[j] / h[i])
    doob_step_rew = ((sp.eye(4) - Q_tilde).inv() * r_vec)[0]
    assert sp.simplify(doob_step_rew + bonus_w - exp_reward_given_win_A) == 0

    # 4) Variance of absorption time tau (starting from A, final step into W or L counts as a step):
    #    m1 = N * 1,  m2 = (2*N - I) * m1,  Var(tau) = m2[0] - m1[0]^2
    ones = sp.ones(4, 1)
    m1 = N * ones
    m2 = (2 * N - sp.eye(4)) * m1
    var_steps_A = sp.Rational(m2[0] - m1[0] ** 2)

    matrix_str = "\n".join(
        f"  {s}  " + "  ".join(f"{x:2d}" for x in row)
        for s, row in zip("ABCD", rows)
    )
    rew_str = ", ".join(f"r({s}) = {r}" for s, r in zip("ABCD", step_rewards))

    prompt = f"""A token moves on a 6-state discrete-time Markov chain with transient states {{A, B, C, D}} and absorbing states {{W, L}}.
The token starts at state **A**. From any transient state, the next state is chosen with probability proportional to the integer transition weight in its row (note that state **B** has a positive self-loop weight!):

      A   B   C   D   W   L
{matrix_str}

**Rewards & Timing:**
- Every transition takes 1 step (including a self-loop from B to B and the final transition into W or L).
- Immediately upon **departing** a transient state $s \\in \\{{A, B, C, D\\}}$ (including on a self-loop from B to B), you collect a step reward: {rew_str}.
- Upon absorbing in **W**, you receive an additional terminal reward of **+{bonus_w}** and stop.
- Upon absorbing in **L**, you receive an additional terminal reward of **{bonus_l}** and stop.

Starting from state **A**, compute all four exact rational quantities:
1. `p_win`: Exact probability of absorbing in **W** rather than **L**.
2. `expected_reward`: Exact unconditional expected total reward (step rewards + terminal reward) until absorption.
3. `expected_reward_given_win`: Exact conditional expected total reward **given** that the token absorbs in **W**.
4. `variance_steps`: Exact unconditional variance $\\operatorname{{Var}}(\\tau)$ of the total number of steps $\\tau$ until absorption (in either W or L).

Return ONLY one JSON object with exact reduced fraction strings in `"p/q"` form (include `"/1"` for integers):
```json
{{
  "p_win": "p/q",
  "expected_reward": "p/q",
  "expected_reward_given_win": "p/q",
  "variance_steps": "p/q"
}}
```"""

    expected = {
        "p_win": _fmt(p_win_A),
        "expected_reward": _fmt(exp_reward_A),
        "expected_reward_given_win": _fmt(exp_reward_given_win_A),
        "variance_steps": _fmt(var_steps_A),
    }
    return prompt, {"expected": expected}


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="math_markov", passed=False, score=0.0, summary=str(exc))
    return grade_fields("math_markov", data, expected)
