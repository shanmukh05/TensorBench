from itertools import permutations
from random import Random


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 1808)
    stops = "ABCDEF"
    nodes = "H" + stops
    loads = dict(zip(stops, [2, 2, 1, -2, -2, -1]))
    pairs = list(zip("ABC", "DEF"))
    # Only retain orders that can be driven by one vehicle.
    orders = []
    for order in permutations(stops):
        if any(order.index(a) > order.index(b) for a, b in pairs):
            continue
        if max(sum(loads[s] for s in order[:i]) for i in range(1, 7)) <= 3:
            orders.append("".join(order))

    for _ in range(500):
        times = {i: {j: rng.randint(2, 10) if i != j else 0 for j in nodes} for i in nodes}
        delays = {i: rng.randint(3, 10) for i in nodes}
        windows = {i: (rng.randint(0, 12), rng.randint(31, 55)) for i in "ABC"}
        windows.update({i: (rng.randint(15, 38), rng.randint(48, 70)) for i in "DEF"})

        def finish(order: str, delayed: str) -> int | None:
            now, prev = 0, "H"
            for s in order + "H":
                now += times[prev][s]
                if prev == delayed:
                    now += delays[prev]
                if s != "H":
                    start, end = windows[s]
                    now = max(start, now)
                    if now > end:
                        return None
                    now += 2
                prev = s
            return now

        robust, nominal = [], []
        for order in orders:
            normal = finish(order, "")
            if normal is None:
                continue
            nominal.append((normal, order))
            outcomes = {s: finish(order, s) for s in nodes}
            if None not in outcomes.values():
                robust.append((max(outcomes.values()), normal, order, outcomes))
        if len(robust) >= 3 and len(nominal) > len(robust) and min(robust)[2] != min(nominal)[1]:
            break
    else:
        raise RuntimeError("Could not construct a nontrivial routing instance")

    worst, normal, order, outcomes = min(robust)
    table = "\n".join(s + " " + " ".join(map(str, times[s].values())) for s in nodes)
    prompt = f"""Leave hub H at minute 0. Visit A through F exactly once and return directly to H.
Collect 2 units at A for D, 2 at B for E, and 1 at C for F. Start empty.
Each delivery requires its own pickup to have occurred. Capacity is 3 units.
Travel times are directed, row to column, with no intermediate stops.
  H A B C D E F
{table}
At each non-hub stop begin service as early as possible inside its inclusive
start window. Wait if early, fail if late. Spend 2 minutes in service, then leave.
Windows: {windows}
At most one leg is delayed. Extra minutes depend on the departure node: {delays}.
The return leg is eligible too. Choose one fixed route valid in every scenario.
Minimize worst return time, then undelayed return time, then alphabetical route.

Return these five fields:
nominal_best: first optimal route if delays were impossible (six-letter string without H).
robust_best: selected robust route in the same format.
normal: undelayed return minute for robust_best (integer).
worst: worst return minute for robust_best (integer).
critical: alphabetically sorted array of departure letters whose single delay
produces that worst return minute for robust_best."""
    return prompt, {
        "expected": {
            "nominal_best": min(nominal)[1],
            "robust_best": order,
            "normal": normal,
            "worst": worst,
            "critical": sorted(s for s, t in outcomes.items() if t == worst),
        }
    }


def verify(artifact: str, context: dict | None = None, **_: object):
    from harness.evaluators.structured import grade_fields, parse_object
    from harness.models_schema import VerificationResult

    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="log_08_robust_route", passed=False, score=0.0, summary=str(exc))
    return grade_fields("log_08_robust_route", data, expected)
