from random import Random


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 8137)
    layers = rng.choice([24, 32, 40])
    heads = rng.choice([4, 8])
    page = rng.choice([16, 32, 64])
    page_kib = page * layers * heads * 128 * 2 * 2 // 1024
    prefixes = {name: rng.randint(4, 10) * page + rng.randrange(1, page) for name in "XY"}
    groups = list("XXXYY")
    rng.shuffle(groups)
    sessions = [(g, rng.randint(20, 310)) for g in groups]
    shared = sum(prefixes[g] // page for g in prefixes)
    residues = [prefixes[g] % page + n for g, n in sessions]

    def used(extra):
        return shared + sum((r + extra + page - 1) // page for r in residues)

    cap = used(0) + rng.randint(22, 71)
    weights = rng.randrange(1500, 5500)
    overhead = rng.randrange(60, 260)
    budget = 1024 * (weights + overhead) + cap * page_kib + rng.randrange(1, page_kib)
    steps = 0
    while used(steps + 1) <= cap:
        steps += 1
    rows = "\n".join(f"{i} {g} {n}" for i, (g, n) in enumerate(sessions, 1))
    prompt = f"""A toy local decoder has {budget} KiB available. Weights occupy {weights} MiB
and fixed overhead occupies {overhead} MiB. Only cache pages consume the rest.
1 MiB = 1024 KiB. 1 KiB = 1024 bytes.

For each token in every one of {layers} layers, store a key and a value,
each containing {heads} heads of 128 scalars at 2 bytes per scalar.
Allocate only whole pages of {page} tokens. Each sequence begins on a page boundary.
A sequence contains its group prefix followed by its own private suffix.
Within a group, all completely filled pages made solely of prefix tokens
are stored once. Each sequence gets a private copy of its partial prefix
page and fills the remainder with suffix tokens, then generated tokens.
No other sharing, evictions, temporary allocations or context limits apply.

Prefix lengths X={prefixes["X"]}, Y={prefixes["Y"]} tokens.
session group private_suffix_tokens
{rows}

Each step adds one token to every session simultaneously. Return integers
page_kib, initial_pages (total physical pages before decoding), max_steps
(largest number of whole steps that fit), unused_kib (free memory after
those steps), and shortage_kib (additional memory needed for one more step)."""
    return prompt, {
        "expected": {
            "page_kib": page_kib,
            "initial_pages": used(0),
            "max_steps": steps,
            "unused_kib": budget - 1024 * (weights + overhead) - used(steps) * page_kib,
            "shortage_kib": used(steps + 1) * page_kib + 1024 * (weights + overhead) - budget,
        }
    }
