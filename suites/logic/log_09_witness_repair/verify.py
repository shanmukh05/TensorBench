from itertools import combinations
from random import Random


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 185)
    names = "ABCDEFGH"
    assignments = ["".join(a) for a in combinations(names, 4)]
    for _ in range(500):
        groups = rng.sample(list(combinations(names, 3)), 10)
        reports = [(group, rng.choice([1, 2])) for group in groups]
        errors = {
            a: [i for i, (g, n) in enumerate(reports, 1) if len(set(a).intersection(g)) != n]
            for a in assignments
        }
        minimum = min(map(len, errors.values()))
        best = [a for a in assignments if len(errors[a]) == minimum]
        if minimum < 2 or not 2 <= len(best) <= 4:
            continue
        shared = set.intersection(*map(set, best))
        if not shared:
            continue
        absent = rng.choice(sorted(shared))
        remaining = [a for a in assignments if absent not in a]
        revised = min(len(errors[a]) for a in remaining)
        survivors = [a for a in remaining if len(errors[a]) == revised]
        if len(survivors) == 1:
            break
    else:
        raise RuntimeError("No valid testimony puzzle")
    lines = "\n".join(f"{i}. {''.join(group)}: {n}" for i, (group, n) in enumerate(reports, 1))
    prompt = f"""Exactly four of A through H attended. Each report states how many
people in its three-letter group attended. Each false report costs one error,
regardless of the magnitude of the discrepancy. Minimize total errors.
{lines}

Represent any set of people as one alphabetically sorted uppercase string.
Return exactly these fields:
errors: smallest possible error count.
optimal: sorted array of ALL distinct optimal attendance strings.
certain: people attending under every optimum (one string).
Now a trusted record proves {absent} was absent. Reconsider ALL possibilities
subject to that fact and the same four-person total. Score the original reports only.
revised: unique new optimal attendance string.
false_reports: ascending integer array of false report numbers under revised."""
    return prompt, {
        "expected": {
            "errors": minimum,
            "optimal": best,
            "certain": "".join(sorted(shared)),
            "revised": survivors[0],
            "false_reports": errors[survivors[0]],
        }
    }


def verify(artifact: str, context: dict | None = None, **_: object):
    from harness.evaluators.structured import grade_fields, parse_object
    from harness.models_schema import VerificationResult

    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="log_09_witness_repair", passed=False, score=0.0, summary=str(exc))
    return grade_fields("log_09_witness_repair", data, expected)
