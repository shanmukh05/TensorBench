from itertools import product
from random import Random


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 2042)
    # Each stage gets a different quality/latency tradeoff.
    rows, table = [], []
    for stage in "ABCD":
        base, time, gain = rng.randint(6, 11), rng.randint(4, 8), rng.randint(2, 8)
        opts = {
            "3": (base, time + rng.randint(1, 3), 0),
            "4": (base + rng.randint(1, 3), time, gain),
            "8": (base + rng.randint(6, 9), time + rng.randint(1, 4), gain + rng.randint(2, 8)),
        }
        table.append(opts)
        rows.extend(f"{stage} {q} {m} {t} {g}" for q, (m, t, g) in opts.items())
    plans = []
    for choices in product("348", repeat=4):
        memory, latency, gain = map(sum, zip(*(opts[q] for opts, q in zip(table, choices))))
        switches = sum(a != b for a, b in zip(choices, choices[1:]))
        plans.append((-gain, latency + 2 * switches, memory + switches, "".join(choices)))

    def choose(mem_limit, time_limit):
        valid = [p for p in plans if p[2] <= mem_limit and p[1] <= time_limit]
        return [min(valid)[3], -min(valid)[0], min(valid)[2], min(valid)[1], len(valid)]

    # All-4 fits both. Seek a budget change that actually changes the optimum.
    _, t4, m4, _ = next(p for p in plans if p[-1] == "4444")
    budgets = [(m4 + m, t4 + t) for m in range(4, 14) for t in range(5, 12)]
    rng.shuffle(budgets)
    for m, t in budgets:
        normal, slow = choose(m, t), choose(m, t - 4)
        if normal[0] != slow[0] and normal[1] > slow[1]:
            break
    data = "\n".join(rows)
    prompt = f"""A local model has four stages executed in order ABCD. Choose one
bit width per stage using these synthetic profiling measurements.
stage bits memory latency quality_gain
{data}

Sum the chosen rows. Every adjacent pair with different widths adds 1 to
total memory and 2 to total latency. No other overhead applies. Both
limits are inclusive. First maximize total quality gain, then minimize
latency, then minimize memory, then choose the smallest four-digit code
formed by concatenating widths in stage order (example "3484").

For each of two independent scenarios, return a five-item array
[code as a string, gain, total memory, total latency, number of all feasible codes].
Use field normal for memory limit {m} and latency limit {t}, and field
tight for memory limit {m} and latency limit {t - 4}. Also return the integer
gain_drop from the normal optimum to the tight one."""
    return prompt, {"expected": {"normal": normal, "tight": slow, "gain_drop": normal[1] - slow[1]}}
