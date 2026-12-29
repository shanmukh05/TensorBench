from fractions import Fraction
from itertools import permutations
from random import Random


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 310)
    jobs = "ABCDEFGH"
    a, b, c, d, e, f, g, h = rng.sample(jobs, 8)
    edges = [(a, d), (a, e), (b, e), (c, f), (d, g), (f, g), (e, h)]
    if rng.choice([True, False]):
        edges.append((b, f))
    rng.shuffle(edges)
    pos = rng.choice([4, 5, 6])
    orders = []
    for order in permutations(jobs):
        at = {job: i for i, job in enumerate(order, 1)}
        if abs(at[d] - at[e]) > 1 and all(at[x] < at[y] for x, y in edges):
            orders.append(order)
    observed = [o for o in orders if o[pos - 1] == f]
    favorable = sum(o.index(h) < o.index(g) for o in observed)
    probability = Fraction(favorable, len(observed))
    rules = ", ".join(f"{x} before {y}" for x, y in edges)
    prompt = f"""Eight jobs A through H run one at a time, each exactly once.
Prerequisites (not necessarily adjacent): {rules}.
Additional constraint: {d} and {e} must not be adjacent in either order.
All schedules satisfying these conditions are equally likely.
You then learn that {f} occupied position {pos} (positions start at 1).

Return exactly four fields:
total = number of valid schedules before learning the position.
observed = number remaining after learning it.
probability = conditional probability that {h} ran before {g} given the position,
as a reduced fraction string p/q (include /1 for integers).
first = alphabetically first remaining complete schedule as an array of eight job letters."""
    return prompt, {"expected": {
        "total": len(orders), "observed": len(observed),
        "probability": f"{probability.numerator}/{probability.denominator}",
        "first": list(observed[0]),
    }}


def verify(artifact: str, context: dict | None = None, **_: object):
    from harness.evaluators.structured import grade_fields, parse_object
    from harness.models_schema import VerificationResult

    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="math_07_release_orders", passed=False, score=0.0, summary=str(exc))
    return grade_fields("math_07_release_orders", data, expected)
