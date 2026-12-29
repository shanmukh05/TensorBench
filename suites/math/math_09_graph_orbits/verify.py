from itertools import product
from random import Random


def canonical(colors):
    # Label classes by order of first occurrence.
    names = {}
    return tuple(names.setdefault(c, len(names)) for c in colors)


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 973)
    ring = {(i, (i + 1) % 8) for i in range(8)}
    choices = [(a, b) for a in range(4) for b in range(a + 2, a + 5)]
    chords = set()
    for a, b in rng.sample(choices, rng.randint(2, 3)):
        chords.add((a, b))
        chords.add(tuple(sorted(((a + 4) % 8, (b + 4) % 8))))
    partitions = set()
    for tail in product(range(4), repeat=7):
        c = (0,) + tail
        if len(set(c)) == 4 and all(c[i] != c[j] for i, j in ring | chords):
            partitions.add(canonical(c))
    orbits, balanced, fixed = set(), set(), 0
    for c in partitions:
        rotated = canonical(c[4:] + c[:4])
        fixed += rotated == c
        representative = min(c, rotated)
        orbits.add(representative)
        if all(c.count(k) == 2 for k in range(4)):
            balanced.add(representative)
    links = ", ".join(f"{a}-{b}" for a, b in sorted(chords))
    prompt = f"""Eight vertices 0 to 7 form a cycle in that order, including edge 7-0.
Add exactly these undirected chords: {links}.
Color each vertex with one of four named colors. All four colors must appear.
Adjacent vertices (including chord endpoints) must have different colors.
A palette permutation renames colors globally. A half-turn maps i to (i+4) mod 8.
No other geometric symmetry is allowed.

Return five integer fields:
named: number of valid colorings before any identifications.
partitions: number after identifying palette permutations alone.
fixed: how many of those partitions are unchanged by a half-turn, allowing color renaming.
orbits: number after identifying both half-turns and palette permutations.
balanced: how many of the orbits use every color exactly twice."""
    return prompt, {
        "expected": {
            "named": 24 * len(partitions),
            "partitions": len(partitions),
            "fixed": fixed,
            "orbits": len(orbits),
            "balanced": len(balanced),
        }
    }


def verify(artifact: str, context: dict | None = None, **_: object):
    from harness.evaluators.structured import grade_fields, parse_object
    from harness.models_schema import VerificationResult

    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="math_09_graph_orbits", passed=False, score=0.0, summary=str(exc))
    return grade_fields("math_09_graph_orbits", data, expected)
