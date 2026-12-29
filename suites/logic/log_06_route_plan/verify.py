import itertools
import random


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = random.Random(seed)
    stops = "ABCDE"
    nodes = "H" + stops
    costs = {a: {b: rng.randint(2, 12) if a != b else 0 for b in nodes} for a in nodes}
    # Construct windows around one feasible journey, then optimize independently.
    windows = {}
    t, prev = 0, "H"
    for stop in "BACED":
        t += costs[prev][stop]
        windows[stop] = (max(0, t - rng.randrange(5, 19)), t + rng.randrange(6, 19))
        t, prev = t + 2, stop

    feasible = []
    for route in itertools.permutations(stops):
        if route.index("B") > route.index("D"):
            continue
        starts = []
        t, prev = 0, "H"
        for stop in route:
            lo, hi = windows[stop]
            start = max(lo, t + costs[prev][stop])
            if start > hi:
                break
            starts.append(start)
            t, prev = start + 2, stop
        else:
            feasible.append((t + costs[prev]["H"], route, starts))

    finish, order, starts = min(feasible)
    matrix = "\n".join(a + " " + " ".join(str(costs[a][b]) for b in nodes) for a in nodes)
    limits = ", ".join(f"{a}={windows[a]}" for a in stops)
    prompt = f"""Leave H at minute 0, visit each of A through E exactly once, then return directly to H.
Visit B before D. Use direct travel times (row to column) with no intermediate stops.
  H A B C D E
{matrix}
Service start windows (inclusive): {limits}
Start service immediately on arrival or wait until the window opens if early.
Service takes 2 minutes per stop, even the last. Depart as soon as service ends.
Minimize the time of return to H. Break ties by lexicographically smallest visit order.
Return order (array of five stop letters excluding H), starts (array of five service
start times in visit order), and finish (minute of return to H)."""
    return prompt, {"expected": {"order": list(order), "starts": starts, "finish": finish}}


def verify(artifact: str, context: dict | None = None, **_: object):
    from harness.evaluators.structured import grade_fields, parse_object
    from harness.models_schema import VerificationResult

    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="log_06_route_plan", passed=False, score=0.0, summary=str(exc))
    return grade_fields("log_06_route_plan", data, expected)
