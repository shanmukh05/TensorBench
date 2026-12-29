from __future__ import annotations

import heapq
from itertools import combinations
from random import Random
from typing import Any

from harness.evaluators.structured import parse_object
from harness.models_schema import VerificationResult

ENTITIES = ("Ada", "Ben", "Cid", "Dan", "Bot", "Pod")
ALL_SET = frozenset(ENTITIES)


def _bank_valid(bank: set[str] | frozenset[str]) -> tuple[bool, str]:
    if "Bot" in bank and "Pod" in bank and "Ada" not in bank:
        return False, "Bot and Pod together without Ada"
    if len(bank) == 1 and "Pod" in bank:
        return False, "Pod left completely alone on a bank"
    if "Cid" in bank and "Dan" in bank and "Ada" not in bank and "Ben" not in bank:
        return False, "Cid and Dan together without Ada or Ben"
    return True, ""


def _boat_valid(
    passengers: tuple[str, ...] | list[str],
    direction: str,
    weights: dict[str, int],
    cap_lr: int,
    cap_rl: int,
) -> tuple[bool, str]:
    if not (1 <= len(passengers) <= 2) or len(set(passengers)) != len(passengers):
        return False, f"invalid passenger list {passengers}"
    unknown = [p for p in passengers if p not in weights]
    if unknown:
        return False, f"unknown entities {unknown}"
    if len(passengers) == 1 and passengers[0] in ("Pod", "Bot"):
        return False, f"{passengers[0]} cannot pilot the boat alone"
    cap = cap_lr if direction == "L->R" else cap_rl
    load = sum(weights[p] for p in passengers)
    if load > cap:
        return False, f"overweight {direction} ({load}kg > {cap}kg) with {passengers}"
    if "Bot" in passengers and "Pod" in passengers and "Ada" not in passengers:
        return False, "Bot and Pod cannot share the boat without Ada"
    return True, ""


def _solve_optimal(
    weights: dict[str, int],
    times: dict[str, int],
    cap_lr: int,
    cap_rl: int,
) -> tuple[int, int, list[tuple[str, tuple[str, ...]]]] | None:
    """Exact Dijkstra minimizing (total_time, num_trips)."""
    start = (ALL_SET, "L")
    goal = (frozenset(), "R")
    pq: list[tuple[int, int, tuple[frozenset[str], str], list[tuple[str, tuple[str, ...]]]]] = [
        (0, 0, start, [])
    ]
    dist: dict[tuple[frozenset[str], str], tuple[int, int]] = {start: (0, 0)}

    while pq:
        t, trips, state, path = heapq.heappop(pq)
        if dist.get(state, (10**9, 10**9)) < (t, trips):
            continue
        if state == goal:
            return t, trips, path
        left, boat = state
        right = ALL_SET - left
        src = left if boat == "L" else right
        direction = "L->R" if boat == "L" else "R->L"
        src_sorted = sorted(src)
        cands: list[tuple[str, ...]] = [(x,) for x in src_sorted] + list(combinations(src_sorted, 2))
        for p in cands:
            ok, _ = _boat_valid(p, direction, weights, cap_lr, cap_rl)
            if not ok:
                continue
            pset = frozenset(p)
            nleft = (left - pset) if boat == "L" else (left | pset)
            nright = ALL_SET - nleft
            if not _bank_valid(nleft)[0] or not _bank_valid(nright)[0]:
                continue
            nxt = (nleft, "R" if boat == "L" else "L")
            nt = t + max(times[x] for x in p)
            ntrips = trips + 1
            if (nt, ntrips) < dist.get(nxt, (10**9, 10**9)):
                dist[nxt] = (nt, ntrips)
                heapq.heappush(pq, (nt, ntrips, nxt, path + [(direction, p)]))
    return None


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 303)
    for _ in range(400):
        cap_rl = rng.choice([65, 70])
        cap_lr = rng.choice([105, 110, 115])
        weights = {
            "Ada": cap_rl + rng.randint(5, 15),   # Strictly > cap_rl: Ada CANNOT return R->L!
            "Ben": cap_rl - rng.randint(0, 8),
            "Cid": rng.randint(50, min(cap_rl, 60)),
            "Dan": rng.randint(45, 55),
            "Bot": rng.randint(30, 40),
            "Pod": rng.randint(20, 30),
        }
        if weights["Ada"] + weights["Bot"] > cap_lr or weights["Ada"] + weights["Pod"] > cap_lr:
            continue
        if weights["Ada"] + weights["Ben"] <= cap_lr:
            continue
        if weights["Cid"] + weights["Dan"] > cap_lr:
            continue
        times = {
            "Ada": rng.randint(2, 5),
            "Ben": rng.randint(1, 3),
            "Cid": rng.randint(8, 13),
            "Dan": rng.randint(6, 11),
            "Bot": rng.randint(4, 10),
            "Pod": rng.randint(1, 4),
        }
        if len(set(times.values())) < 5:
            continue
        sol = _solve_optimal(weights, times, cap_lr, cap_rl)
        if sol is None:
            continue
        opt_time, opt_trips, _ = sol
        if opt_trips >= 9:
            break
    else:
        raise RuntimeError("Could not generate nontrivial river crossing instance")

    table_lines = "\n".join(
        f"- `{name}`: weight **{weights[name]} kg**, crossing speed **{times[name]} min**"
        for name in ENTITIES
    )
    prompt = f"""Six entities start on the **LEFT** bank of a fast river and must ALL reach the **RIGHT** bank:
{table_lines}

**Strict Rules (checked automatically after every move):**
1. The boat starts on the `LEFT` bank and alternates strictly between `L->R` (downstream) and `R->L` (upstream).
2. Each trip carries **1 or 2 entities** (never empty).
3. **Asymmetric Weight Limits**:
   - Going downstream (`L->R`): total passenger weight must be **<= {cap_lr} kg**.
   - Going upstream (`R->L`): total passenger weight must be **<= {cap_rl} kg** (note that any entity heavier than {cap_rl} kg can NEVER cross upstream!).
4. **Pilot Rule**: Neither `Bot` nor `Pod` may cross alone (if `Bot` or `Pod` is in the boat, another entity must accompany them).
5. **Interference Rule**: `Bot` and `Pod` may NEVER be together (on either bank after landing, OR together inside the boat) UNLESS `Ada` is also present with them.
6. **Security Rule**: `Pod` may NEVER be left completely alone on a bank after a trip lands.
7. **Supervision Rule**: `Cid` and `Dan` may NEVER be together on a bank after a trip lands UNLESS `Ada` or `Ben` is also on that bank.
8. **Crossing Time**: A trip takes `max(crossing speed of passengers in the boat)` minutes.

Find a valid sequence of crossings transferring all 6 entities to the `RIGHT` bank that **minimizes total crossing time** (breaking ties by fewest crossings).

Return ONLY one JSON object with these exact keys:
```json
{{
  "total_time": 0,
  "moves": [
    {{"direction": "L->R", "passengers": ["Name1", "Name2"]}},
    {{"direction": "R->L", "passengers": ["Name1"]}}
  ]
}}
```"""

    ctx = {
        "weights": weights,
        "times": times,
        "cap_lr": cap_lr,
        "cap_rl": cap_rl,
        "opt_time": opt_time,
        "opt_trips": opt_trips,
    }
    return prompt, ctx


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    ctx = context if (context and "weights" in context) else build_prompt(seed=0)[1]
    weights: dict[str, int] = ctx["weights"]
    times: dict[str, int] = ctx["times"]
    cap_lr: int = ctx["cap_lr"]
    cap_rl: int = ctx["cap_rl"]
    opt_time: int = ctx["opt_time"]
    opt_trips: int = ctx["opt_trips"]

    try:
        data = parse_object(artifact)
        if set(data.keys()) != {"total_time", "moves"}:
            raise ValueError(f"Expected exact keys total_time and moves, got {sorted(data.keys())}")
        reported_time = data["total_time"]
        if type(reported_time) is not int:
            raise ValueError("total_time must be an integer")
        moves = data["moves"]
        if not isinstance(moves, list) or not moves or any(
            not isinstance(m, dict) or not isinstance(m.get("passengers"), list) for m in moves
        ):
            raise ValueError("Expected a nonempty list of move objects with passenger lists")
    except Exception as exc:
        return VerificationResult(
            verifier="river_crossing_sim",
            passed=False,
            score=0.0,
            summary=f"Invalid moves JSON: {exc}",
        )

    left = set(ENTITIES)
    right: set[str] = set()
    boat = "L"
    actual_time = 0

    for idx, mv in enumerate(moves, start=1):
        direction = str(mv.get("direction", "")).upper().replace(" ", "")
        passengers = [str(p).strip() for p in mv.get("passengers", [])]

        expected_dir = "L->R" if boat == "L" else "R->L"
        if direction != expected_dir:
            return VerificationResult(
                verifier="river_crossing_sim",
                passed=False,
                score=0.05,
                summary=f"Move {idx}: wrong direction '{direction}', expected '{expected_dir}'",
            )

        ok_boat, boat_reason = _boat_valid(passengers, direction, weights, cap_lr, cap_rl)
        if not ok_boat:
            return VerificationResult(
                verifier="river_crossing_sim",
                passed=False,
                score=0.1,
                summary=f"Move {idx}: {boat_reason}",
            )

        src = left if boat == "L" else right
        dst = right if boat == "L" else left
        for p in passengers:
            if p not in src:
                return VerificationResult(
                    verifier="river_crossing_sim",
                    passed=False,
                    score=0.1,
                    summary=f"Move {idx}: '{p}' is not on departure bank {sorted(src)}",
                )
            src.remove(p)
            dst.add(p)

        actual_time += max(times[p] for p in passengers)
        boat = "R" if boat == "L" else "L"

        for bank_name, bank_set in (("LEFT", left), ("RIGHT", right)):
            ok_bank, reason = _bank_valid(bank_set)
            if not ok_bank:
                return VerificationResult(
                    verifier="river_crossing_sim",
                    passed=False,
                    score=0.15,
                    summary=f"Move {idx}: {bank_name} bank violation — {reason} (bank={sorted(bank_set)})",
                )

    if right != set(ENTITIES) or left:
        return VerificationResult(
            verifier="river_crossing_sim",
            passed=False,
            score=0.25,
            summary=f"Moves valid, but goal not reached (LEFT={sorted(left)}, RIGHT={sorted(right)})",
        )

    time_matches = reported_time == actual_time
    if actual_time == opt_time and len(moves) == opt_trips and time_matches:
        return VerificationResult(
            verifier="river_crossing_sim",
            passed=True,
            score=1.0,
            summary=f"Optimal valid solution: {actual_time} min in {len(moves)} crossings!",
            details={"total_time": actual_time, "num_moves": len(moves), "opt_time": opt_time, "opt_trips": opt_trips},
        )

    if actual_time == opt_time and len(moves) == opt_trips and not time_matches:
        return VerificationResult(
            verifier="river_crossing_sim",
            passed=False,
            score=0.75,
            summary=f"Optimal schedule ({actual_time} min, {len(moves)} trips) but reported total_time={reported_time}",
            details={"actual_time": actual_time, "reported_time": reported_time, "opt_time": opt_time},
        )

    return VerificationResult(
        verifier="river_crossing_sim",
        passed=False,
        score=0.5 if time_matches else 0.35,
        summary=(
            f"Valid but suboptimal: got ({actual_time} min, {len(moves)} trips), "
            f"optimal is ({opt_time} min, {opt_trips} trips)"
        ),
        details={"actual_time": actual_time, "num_moves": len(moves), "opt_time": opt_time, "opt_trips": opt_trips},
    )
