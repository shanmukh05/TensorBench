from heapq import heappop, heappush
from random import Random


def depths(grid):
    # Multi-source minimax distances from the boundary.
    edge = {k for k in grid if k[0] in "AF" or k[1] in "16"}
    heap = sorted((grid[k], k) for k in edge)
    level = {}
    while heap:
        h, pos = heappop(heap)
        if pos in level:
            continue
        level[pos] = h
        r, c = map(ord, pos)
        for i, j in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            neighbor = chr(r + i) + chr(c + j)
            if neighbor in grid and neighbor not in level:
                heappush(heap, (max(h, grid[neighbor]), neighbor))
    return {k: level[k] - v for k, v in grid.items() if k not in edge}


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 3069)
    for _ in range(200):
        grid = {
            r + c: rng.randint(5, 9) if r in "AF" or c in "16" else rng.randint(1, 8)
            for r in "ABCDEF"
            for c in "123456"
        }
        outlet = rng.choice([k for k in grid if (k[0] in "AF") != (k[1] in "16")])
        old, new = depths(grid), depths({**grid, outlet: 1})
        changed = sorted(k for k in old if old[k] != new[k])
        if 3 <= len(changed) <= 11 and max(new.values()) > 0:
            break
    else:
        raise ValueError("No nontrivial drainage instance")
    grid_text = "\n".join(r + " " + " ".join(str(grid[r + c]) for c in "123456") for r in "ABCDEF")
    prompt = f"""This map gives integer ground heights. Rows A to F run north
to south, columns 1 to 6 west to east. Every cell has area 1.
  1 2 3 4 5 6
{grid_text}

Water moves only between cells sharing a side. The outermost rows and
columns drain freely. After heavy rain an interior cell's water surface
is the minimum, over paths from that cell to any boundary cell,
of the maximum ground height along the path, including both ends.
Depth equals surface minus ground height. Volume is the sum of depths.
Now lower the boundary cell {outlet} to height 1 and recompute.

Return integer volumes before, after and drained (before minus after).
Return changed as a sorted array of all interior cell IDs whose depths
changed, using row letter then column number. Return deepest as a sorted
array of all interior IDs tied for maximum depth after lowering the outlet.
Return row_totals as an array of four integer volumes after lowering,
in order B,C,D,E."""
    before, after = sum(old.values()), sum(new.values())
    return prompt, {
        "expected": {
            "before": before,
            "after": after,
            "drained": before - after,
            "changed": changed,
            "deepest": sorted(k for k in new if new[k] == max(new.values())),
            "row_totals": [sum(v for k, v in new.items() if k[0] == r) for r in "BCDE"],
        }
    }
