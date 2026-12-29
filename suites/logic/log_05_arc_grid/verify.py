from __future__ import annotations

from random import Random
from typing import Any

from harness.evaluators.structured import parse_object
from harness.models_schema import VerificationResult


def _rotate_cw(g: list[list[int]], k: int) -> list[list[int]]:
    out = [row[:] for row in g]
    for _ in range(k % 4):
        n = len(out)
        out = [[out[n - 1 - r][c] for r in range(n)] for c in range(n)]
    return out


def apply_arc_rules(grid: list[list[int]]) -> list[list[int]]:
    """Apply the 3 compositional spatial rules on a 9x9 grid."""
    n = len(grid)
    if all(grid[n - 1][c] == 4 for c in range(n)):
        rot = 0  # DOWN
    elif all(grid[r][0] == 4 for r in range(n)):
        rot = 3  # LEFT -> rotate 270 CW puts col 0 at row n-1
    elif all(grid[0][c] == 4 for c in range(n)):
        rot = 2  # UP -> rotate 180 puts row 0 at row n-1
    elif all(grid[r][n - 1] == 4 for r in range(n)):
        rot = 1  # RIGHT -> rotate 90 CW puts col n-1 at row n-1
    else:
        raise ValueError("Grid must contain a solid color-4 border edge")

    g = _rotate_cw(grid, rot)
    assert all(g[n - 1][c] == 4 for c in range(n))

    # Rule 1: Gravity DOWN for 3 and 5 (stopped by 4, 1, or already-settled particles)
    after_g = [[0] * n for _ in range(n)]
    for c in range(n):
        write_r = n - 1
        for r in range(n - 1, -1, -1):
            v = g[r][c]
            if v in (1, 4):
                after_g[r][c] = v
                write_r = r - 1
            elif v in (3, 5):
                while write_r >= 0 and after_g[write_r][c] != 0:
                    write_r -= 1
                after_g[write_r][c] = v
                write_r -= 1

    # Rule 2: Orthogonal contact with color-1 wall transforms 3->7 and 5->8
    after_r = [row[:] for row in after_g]
    for r in range(n):
        for c in range(n):
            if after_g[r][c] in (3, 5):
                touches = any(
                    0 <= r + dr < n and 0 <= c + dc < n and after_g[r + dr][c + dc] == 1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                )
                if touches:
                    after_r[r][c] = 7 if after_g[r][c] == 3 else 8

    # Rule 3: Simultaneous clear same-color line bridges (0->6 between matching 7s or matching 8s)
    after_b = [row[:] for row in after_r]
    for r in range(n):
        for c1 in range(n):
            if after_r[r][c1] not in (7, 8):
                continue
            for c2 in range(c1 + 2, n):
                if after_r[r][c2] == after_r[r][c1]:
                    if all(after_r[r][cc] == 0 for cc in range(c1 + 1, c2)):
                        for cc in range(c1 + 1, c2):
                            after_b[r][cc] = 6
                    break
                if after_r[r][c2] != 0:
                    break
    for c in range(n):
        for r1 in range(n):
            if after_r[r1][c] not in (7, 8):
                continue
            for r2 in range(r1 + 2, n):
                if after_r[r2][c] == after_r[r1][c]:
                    if all(after_r[rr][c] == 0 for rr in range(r1 + 1, r2)):
                        for rr in range(r1 + 1, r2):
                            after_b[rr][c] = 6
                    break
                if after_r[r2][c] != 0:
                    break

    return _rotate_cw(after_b, (4 - rot) % 4)


def _bridge_stats(out: list[list[int]]) -> tuple[int, int, bool, bool]:
    n = len(out)
    h_cnt = v_cnt = 0
    has_7_bridge = has_8_bridge = False
    for r in range(n):
        c = 0
        while c < n:
            if out[r][c] in (7, 8):
                val = out[r][c]
                c2 = c + 1
                while c2 < n and out[r][c2] == 6:
                    c2 += 1
                if c2 > c + 1 and c2 < n and out[r][c2] == val:
                    h_cnt += 1
                    if val == 7:
                        has_7_bridge = True
                    else:
                        has_8_bridge = True
                    c = c2
                    continue
            c += 1
    for c in range(n):
        r = 0
        while r < n:
            if out[r][c] in (7, 8):
                val = out[r][c]
                r2 = r + 1
                while r2 < n and out[r2][c] == 6:
                    r2 += 1
                if r2 > r + 1 and r2 < n and out[r2][c] == val:
                    v_cnt += 1
                    if val == 7:
                        has_7_bridge = True
                    else:
                        has_8_bridge = True
                    r = r2
                    continue
            r += 1
    return h_cnt, v_cnt, has_7_bridge, has_8_bridge


def _gen_board_down(
    rng: Random,
    *,
    need_h: bool = False,
    need_v: bool = False,
    need_7_bridge: bool = False,
    need_8_bridge: bool = False,
) -> tuple[list[list[int]], list[list[int]]]:
    n = 9
    for _ in range(4000):
        g = [[0] * n for _ in range(n)]
        for c in range(n):
            g[n - 1][c] = 4
        # Place 5-7 small 1-walls at varied heights (including aligned pairs to encourage bridges)
        rows_used = [rng.randint(3, 7) for _ in range(rng.randint(5, 7))]
        for r in rows_used:
            c = rng.randint(0, n - 1)
            g[r][c] = 1
            if rng.random() < 0.45 and c + 1 < n:
                g[r][c + 1] = 1
        empties = [(r, c) for r in range(7) for c in range(n) if g[r][c] == 0]
        pts = rng.sample(empties, rng.randint(10, 13))
        for r, c in pts:
            g[r][c] = rng.choice([3, 5])
        out = apply_arc_rules(g)
        flat = [v for row in out for v in row]
        if flat.count(7) < 2 or flat.count(8) < 2:
            continue
        if 3 not in flat or 5 not in flat:
            continue
        if flat.count(6) < 3:
            continue
        moved = sum(1 for r in range(n - 1) for c in range(n) if g[r][c] in (3, 5) and out[r][c] == 0)
        if moved < 5:
            continue
        h_cnt, v_cnt, b7, b8 = _bridge_stats(out)
        if need_h and h_cnt == 0:
            continue
        if need_v and v_cnt == 0:
            continue
        if need_7_bridge and not b7:
            continue
        if need_8_bridge and not b8:
            continue
        return g, out
    raise RuntimeError("Could not generate qualifying 9x9 ARC board")


def _fmt_grid(g: list[list[int]]) -> str:
    return "\n".join(" ".join(str(v) for v in row) for row in g)


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 505)
    # Permute the 4 cardinal orientations: 3 in training, 4th unseen orientation in test!
    rots = [0, 1, 2, 3]
    rng.shuffle(rots)

    # In the canonical DOWN frame, clear bridges are perpendicular to gravity (horizontal),
    # which become vertical when rotated into LEFT or RIGHT gravity orientations.
    specs = [
        dict(need_h=True, need_v=False, need_7_bridge=True, need_8_bridge=False),
        dict(need_h=True, need_v=False, need_7_bridge=False, need_8_bridge=True),
        dict(need_h=True, need_v=False, need_7_bridge=True, need_8_bridge=True),
        dict(need_h=True, need_v=False, need_7_bridge=True, need_8_bridge=True),
    ]

    pairs: list[tuple[list[list[int]], list[list[int]]]] = []
    for rot, sp in zip(rots, specs):
        g_down, o_down = _gen_board_down(rng, **sp)
        g = _rotate_cw(g_down, rot)
        o = _rotate_cw(o_down, rot)
        assert apply_arc_rules(g) == o
        pairs.append((g, o))

    train_pairs = pairs[:3]
    test_in, test_out = pairs[3]

    examples_md = []
    for idx, (inp, out) in enumerate(train_pairs, 1):
        examples_md.append(
            f"**Example {idx}:**\nInput:\n```\n{_fmt_grid(inp)}\n```\nOutput:\n```\n{_fmt_grid(out)}\n```"
        )

    prompt = (
        "Deduce the exact set of interacting spatial rules transforming each 9x9 integer `Input` "
        "grid into its `Output` grid, then apply those exact rules to the `Test Input` grid.\n\n"
        + "\n\n".join(examples_md)
        + f"\n\n**Test Input (9x9):**\n```\n{_fmt_grid(test_in)}\n```\n\n"
        "Return ONLY one JSON object containing the exact 9x9 predicted output grid:\n"
        "```json\n"
        "{\n"
        '  "output": [\n'
        "    [0, 0, 0, 0, 0, 0, 0, 0, 0]\n"
        "  ]\n"
        "}\n"
        "```"
    )
    return prompt, {"expected": {"output": test_out}}


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    expected_grid = ((context or {}).get("expected") or build_prompt(seed=0)[1]["expected"])["output"]
    try:
        data = parse_object(artifact)
        if set(data.keys()) != {"output"}:
            raise ValueError(f"Expected single key 'output', got {sorted(data.keys())}")
        grid = data["output"]
        if (
            not isinstance(grid, list)
            or len(grid) != 9
            or any(
                not isinstance(row, list) or len(row) != 9 or any(type(v) is not int for v in row)
                for row in grid
            )
        ):
            raise ValueError("Expected 9 rows of 9 integers")
    except Exception as exc:
        return VerificationResult(
            verifier="arc_grid", passed=False, score=0.0, summary=f"Invalid 9x9 grid JSON: {exc}"
        )

    matches = sum(1 for r in range(9) for c in range(9) if grid[r][c] == expected_grid[r][c])
    exact = matches == 81
    # Strict frontier scoring: partial credit only above 70/81 cells
    score = 1.0 if exact else round(max(0.0, (matches - 70) / 11.0), 3)
    return VerificationResult(
        verifier="arc_grid",
        passed=exact,
        score=score,
        summary=f"Cell accuracy: {matches}/81 ({'EXACT MATCH' if exact else 'MISMATCH'})",
        details={"cells_matched": matches, "total_cells": 81},
    )
