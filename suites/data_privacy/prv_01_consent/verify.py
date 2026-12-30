from random import Random


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 8700)
    names = rng.sample(range(100, 999), 8)
    aliases = {str(code): "ABCD"[i // 2] for i, code in enumerate(names)}
    events, records = [], []
    for i in range(4):
        x, y = map(str, names[i * 2 : i * 2 + 2])
        p, q = rng.sample(["usage", "survey"], 2)
        # A later arrival with an earlier effective date supersedes the first grant
        # for some records but does not supersede the later renewal.
        events.extend(
            [
                (1, 1, x, p, "grant"),
                (rng.randint(3, 5), rng.randint(9, 11), y, p, "deny"),
                (7, 8, x, p, "grant" if i % 2 else "deny"),
                (2, 4, y, q, "grant" if i % 2 else "deny"),
                (2, 10, x, q, "deny" if i % 2 else "grant"),
            ]
        )
        records.extend(
            [
                (y, p, rng.randint(4, 6)),
                (x, p, rng.randint(7, 9)),
                (x, q, rng.randint(2, 8)),
                (y, q, rng.randint(1, 7)),
            ]
        )
    rng.shuffle(events)
    rng.shuffle(records)
    entries = {f"R{i:02}": r for i, r in enumerate(records, 1)}

    def allowed(cutoff):
        result = set()
        for key, (code, purpose, day) in entries.items():
            if day > cutoff:
                continue
            matches = [
                (effective, arrival, action)
                for effective, arrival, who, scope, action in events
                if aliases[code] == aliases[who]
                and scope == purpose
                and effective <= day
                and arrival <= cutoff
            ]
            if matches and max(matches)[2] == "grant":
                result.add(key)
        return result

    first, final = allowed(8), allowed(11)
    lines = "\n".join(" ".join(map(str, row)) for row in events)
    items = "\n".join(f"{r} {c} {p} {d}" for r, (c, p, d) in entries.items())
    prompt = f"""A fictional offline app exports records under a purpose-specific rule.
Two codes with the same owner refer to one account. Owner map: {aliases}

For a report at cutoff C, consider records dated at most C. Use only events
that arrived by C and took effect on or before the record date. Among
events for that owner and purpose choose the latest effective date,
breaking ties by latest arrival. A grant permits export, deny or no match
blocks it. Recompute from scratch at each cutoff. Dates are integer days.

effective arrival code purpose action
{lines}

record code purpose date
{items}

Return only record IDs, never owner names or account codes. Use four
sorted string arrays: day8 and day11 (permitted IDs at each cutoff),
withdrawn (in day8 only), and restored (in day11 only with record date <=8)."""
    return prompt, {
        "expected": {
            "day8": sorted(first),
            "day11": sorted(final),
            "withdrawn": sorted(first - final),
            "restored": sorted(k for k in final - first if entries[k][2] <= 8),
        }
    }
