from fractions import Fraction
from random import Random

import sympy as sp


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 846)
    # Transient states A-D followed by success and failure.
    rows = [[0, 2, 1, 0, 0, 0], [1, 0, 0, 2, 1, 0], [0, 2, 0, 1, 0, 1], [1, 0, 1, 0, 2, 1]]
    for row in rows:
        for j, value in enumerate(row):
            if value:
                row[j] = rng.randint(1, 4)

    def solve(weights):
        p = sp.Matrix([[sp.Rational(n, sum(row)) for n in row] for row in weights])
        q, win = p[:, :4], p[:, 4]
        fundamental = (sp.eye(4) - q).inv()
        success = fundamental * win
        # E[T 1_win] = P(win) + Q E[T 1_win].
        duration = (fundamental * success)[0] / success[0]
        # Killing paths on first entry to C retains exactly the wins avoiding C.
        q[:, 2] = sp.zeros(4, 1)
        avoid = ((sp.eye(4) - q).inv() * win)[0]
        return success[0], duration, 1 - avoid / success[0]

    win, duration, visited = solve(rows)
    altered = [row.copy() for row in rows]
    altered[3][2] -= 1
    altered[3][5] += 1
    counterfactual = solve(altered)[0]
    matrix = "\n".join(f"{s} " + " ".join(map(str, row)) for s, row in zip("ABCD", rows))
    prompt = f"""Start in A. Each step costs one time unit. Choose a destination with probability
proportional to its integer weight in the current row. Stop on first reaching
W (success) or L (failure). The final transition counts as a step.
  A B C D W L
{matrix}
Return four reduced fraction strings in p/q form, including /1 for integers:
win: probability of success.
steps_given_win: expected number of steps conditional on success.
visit_c_given_win: probability of visiting C at least once conditional on success.
delta: new minus old probability of success if one unit of weight in row D
is moved from column C to column L for every departure from D. The first
three answers use the original matrix."""
    answers = [win, duration, visited, counterfactual - win]
    keys = ["win", "steps_given_win", "visit_c_given_win", "delta"]
    expected = {}
    for key, value in zip(keys, answers):
        f = Fraction(value)
        expected[key] = f"{f.numerator}/{f.denominator}"
    return prompt, {"expected": expected}


def verify(artifact: str, context: dict | None = None, **_: object):
    from harness.evaluators.structured import grade_fields, parse_object
    from harness.models_schema import VerificationResult

    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="math_08_competing_exits", passed=False, score=0.0, summary=str(exc))
    return grade_fields("math_08_competing_exits", data, expected)
