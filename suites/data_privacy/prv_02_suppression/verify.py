from itertools import combinations, product
from random import Random


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 1350)
    cells = [r + c for r in "ABC" for c in "1234"]
    cols = rng.sample("1234", 3)
    small = {r + c for r, c in zip("ABC", cols)}
    counts = {k: rng.randint(1, 3) if k in small else rng.randint(4, 12) for k in cells}
    # Find all possible unions of one protecting rectangle per mandatory cell.
    choices = [
        [{r + c, other + c, r + j, other + j} for other in "ABC" if other != r for j in "1234" if j != c]
        for r, c in sorted(small)
    ]
    candidates = {tuple(sorted(set.union(*rects) - small)) for rects in product(*choices)}
    costs = sorted((sum(counts[k] for k in added), added) for added in candidates)
    best, chosen = costs[0]
    winners = [s for cost, s in costs if cost == best]
    hidden = set(chosen) | small
    visible = sorted(set(cells) - hidden)
    rectangles = sum(
        {a + x, a + y, b + x, b + y} <= hidden
        for a, b in combinations("ABC", 2)
        for x, y in combinations("1234", 2)
    )
    grid = "\n".join(f"{r} " + " ".join(str(counts[r + c]) for c in "1234") for r in "ABC")
    prompt = f"""A fictional reporting policy hides small cells in a count table.
Rows are A,B,C and columns are 1,2,3,4. Cell IDs combine row and column (e.g. B3).
   1 2 3 4
{grid}

Mandatory cells have counts below 4. Hide all mandatory cells. For each
mandatory cell there must be two distinct rows and two distinct columns
whose four intersections are all hidden, with this cell among them.
Rows and columns need not be adjacent. Rectangles may overlap.

Minimize the sum of counts in the additional hidden cells. Count distinct
optimal additional-cell sets, ignoring which rectangles justify them.
For ties choose the lexicographically first sorted array of additional cell IDs.
Return mandatory, additional and visible as sorted arrays of IDs for the
chosen plan. Return cost (sum for additional cells only), optima (number
of optimal sets before tie breaking), and rectangles (number of distinct
fully hidden rectangles in the chosen plan) as integers."""
    return prompt, {
        "expected": {
            "mandatory": sorted(small),
            "additional": list(chosen),
            "visible": visible,
            "cost": best,
            "optima": len(winners),
            "rectangles": rectangles,
        }
    }
