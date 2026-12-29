from random import Random


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 713)
    balances = {key: rng.randrange(8, 17) for key in "ABCD"}
    initial = balances.copy()
    applied, rejected, duplicates, snapshots, lines = [], [], [], [], []
    seen = set()
    events = []
    for i in range(1, 29):
        cmd = {4: "SAVE", 7: "SAVE", 10: "ROLLBACK", 12: "COMMIT",
               15: "SAVE", 17: "SAVE", 20: "COMMIT", 22: "ROLLBACK"}.get(i)
        if cmd:
            lines.append(cmd)
            if cmd == "SAVE":
                snapshots.append((balances.copy(), applied.copy()))
            elif cmd == "COMMIT":
                snapshots.pop()
            else:
                balances, applied = snapshots.pop()
        prior = {8: 3, 11: 7, 14: 6, 21: 18, 24: 16, 26: 19}.get(i)
        if prior:
            event = events[prior - 1]
        else:
            source, dest = rng.sample("ABCD", 2)
            event = (f"E{i:02d}", source, dest, rng.randint(3, 13))
        events.append(event)
        eid, source, dest, units = event
        lines.append(f"{eid} {source} {dest} {units}")
        if eid in seen:
            duplicates.append(eid)
            continue
        seen.add(eid)
        if balances[source] < units:
            rejected.append(eid)
        else:
            balances[source] -= units
            balances[dest] += units
            applied.append(eid)

    prompt = f"""Initial inventory: {initial}. Read top to bottom.
An event is ID, source, destination, units. Ignore repeated IDs and log each repeat
in duplicates. Mark an ID seen on its first occurrence even if rejected or later rolled back.
Reject and log a first occurrence in rejected if source has too few units.
Otherwise move the units atomically and append the ID to applied.
SAVE pushes a snapshot of balances and applied only. ROLLBACK restores and pops the
top snapshot. COMMIT discards the top snapshot without changing current state.
Neither operation changes seen IDs, duplicates or rejected.

""" + "\n".join(lines) + """

Return balances (object of four integers keyed by warehouse), applied, rejected,
and duplicates (each an array of event ID strings in processing order)."""
    return prompt, {"expected": {
        "balances": balances, "applied": applied, "rejected": rejected, "duplicates": duplicates,
    }}


def verify(artifact: str, context: dict | None = None, **_: object):
    from harness.evaluators.structured import grade_fields, parse_object
    from harness.models_schema import VerificationResult

    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="log_07_event_replay", passed=False, score=0.0, summary=str(exc))
    return grade_fields("log_07_event_replay", data, expected)
