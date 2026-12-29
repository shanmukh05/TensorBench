from __future__ import annotations

import math
from random import Random
from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 101)

    # 1. Nested container chain (defeats memorized "inverted vase -> counter" reflex)
    q1_variant = rng.choice(["sealed_lid", "open_lid_table", "open_lid_no_invert", "open_lid_counter"])
    if q1_variant == "sealed_lid":
        q1_text = (
            "On the kitchen `counter`, a steel marble sits inside a glass jar whose threaded lid is "
            "screwed tightly shut. The sealed jar sits upright inside an open wide-mouth cup. "
            "You carry the cup (with the jar inside) to the dining `table`, turn the cup completely "
            "upside down on the `table` so the jar slides out onto the `table`, lift the empty "
            "upside-down cup and set it on the `shelf`, and then pick up the jar from the `table` "
            "and place it on the `desk`. Where is the marble now? "
            'Answer one of: `"counter"`, `"table"`, `"shelf"`, `"desk"`.'
        )
        q1_ans = "desk"
    elif q1_variant == "open_lid_table":
        q1_text = (
            "On the kitchen `counter`, a loose steel marble sits inside an open glass jar (no lid; "
            "nothing is glued or magnetic). That open jar sits upright inside an open wide-mouth cup. "
            "You carry the cup (with the jar inside) to the dining `table` (which has a raised rim so "
            "nothing rolls off), turn the cup completely upside down over the `table` so the jar lands "
            "upside down and any loose object falls onto the `table`, lift the upside-down cup to the "
            "`shelf`, and then lift the upside-down jar straight up (without covering its mouth or "
            "scooping the marble) and place it on the `desk`. Where is the marble now? "
            'Answer one of: `"counter"`, `"table"`, `"shelf"`, `"desk"`.'
        )
        q1_ans = "table"
    elif q1_variant == "open_lid_no_invert":
        q1_text = (
            "On the kitchen `counter`, a loose steel marble sits inside an open glass jar (no lid; "
            "solid bottom). The open jar sits upright inside an open wide-mouth cup. "
            "You carry the cup (with the jar inside) upright to the dining `table`, reach in and lift "
            "the upright jar straight out of the cup without tilting or inverting it, set the jar "
            "upright on the `desk`, and then turn the now-empty cup upside down on the `shelf`. "
            "Where is the marble now? "
            'Answer one of: `"counter"`, `"table"`, `"shelf"`, `"desk"`.'
        )
        q1_ans = "desk"
    else:
        q1_text = (
            "On the kitchen `counter` (which has a raised edge so nothing rolls off), a loose steel "
            "marble sits inside an open glass jar (no lid; nothing is glued or magnetic), which sits "
            "upright inside an open wide-mouth cup. Right there on the `counter`, you turn the cup "
            "completely upside down so the jar lands upside down and the marble drops onto the "
            "`counter`. You lift the empty cup and place it on the `table`, then lift the upside-down "
            "jar straight up (without scooping the marble) and carry it to the `desk`. "
            "Where is the marble now? "
            'Answer one of: `"counter"`, `"table"`, `"shelf"`, `"desk"`.'
        )
        q1_ans = "counter"

    # 2. Counter-SimpleBench car/logistics trap
    dist = rng.choice([55, 65, 75, 85, 95])
    q2_variant = rng.choice(["already_at_wash", "dead_battery", "working_car_home"])
    if q2_variant == "already_at_wash":
        q2_text = (
            f"Earlier today I dropped my car off at the car wash and walked home; my car is still "
            f"parked at the car wash right now. The car wash is {dist} meters from my house, and I "
            f"have no other vehicle. I want to go pay and drive my clean car home. "
            f'Should I `"walk"` or `"drive"` to the car wash?'
        )
        q2_ans = "walk"
    elif q2_variant == "dead_battery":
        q2_text = (
            f"My only car is parked in my driveway at home, and its battery is completely dead so the "
            f"engine cannot start (no jump-starter or tow truck is available). I want to buy a "
            f"replacement battery from an auto parts store {dist} meters from my house. "
            f'Should I `"walk"` or `"drive"` to the store?'
        )
        q2_ans = "walk"
    else:
        q2_text = (
            f"My working car is parked in my driveway at home. I want to wash it at the automated "
            f"drive-through car wash {dist} meters from my house (there is no mobile wash service). "
            f'Should I `"walk"` or `"drive"` to the car wash?'
        )
        q2_ans = "drive"

    # 3. Limited-capacity 2-sided skillet scheduling (defeats both egg-reflex and naive batching)
    cap, n_steaks = rng.choice([(4, 6), (4, 5), (4, 10), (5, 7), (6, 8), (6, 9), (2, 3), (4, 9)])
    side_min = rng.choice([4, 5, 6, 7])
    rounds = math.ceil(2 * n_steaks / cap)
    q3_ans = rounds * side_min
    q3_text = (
        f"A flat cast-iron skillet holds at most {cap} steaks at once. Each steak must be seared "
        f"for exactly {side_min} minutes on Side A and {side_min} minutes on Side B (in any order; "
        f"a steak may be taken off after Side A and returned later for Side B, with zero flip or "
        f"swap overhead). What is the minimum total number of minutes needed to completely sear "
        f"{n_steaks} steaks? (Single integer.)"
    )

    # 4. Relative motion / moving frame smoke direction
    q4_variant = rng.choice(["tailwind_faster", "tailwind_slower", "exact_match", "electric"])
    if q4_variant == "tailwind_faster":
        v_train = rng.choice([50, 60, 70])
        v_wind = v_train + rng.choice([25, 30, 40])
        q4_text = (
            f"A coal-fired steam locomotive travels due north at {v_train} km/h on a straight track. "
            f"A steady tailwind blows from the south (toward the north) at {v_wind} km/h relative to "
            f"the ground. As seen by an observer standing on the locomotive, in which direction does "
            f'the smoke trail from the smokestack? Answer one of: `"north"`, `"south"`, `"straight up"`, `"none"`.'
        )
        q4_ans = "north"
    elif q4_variant == "tailwind_slower":
        v_train = rng.choice([80, 90, 100])
        v_wind = v_train - rng.choice([25, 30, 40])
        q4_text = (
            f"A coal-fired steam locomotive travels due north at {v_train} km/h on a straight track. "
            f"A steady tailwind blows from the south (toward the north) at {v_wind} km/h relative to "
            f"the ground. As seen by an observer standing on the locomotive, in which direction does "
            f'the smoke trail from the smokestack? Answer one of: `"north"`, `"south"`, `"straight up"`, `"none"`.'
        )
        q4_ans = "south"
    elif q4_variant == "exact_match":
        v_train = rng.choice([60, 75, 80])
        q4_text = (
            f"A coal-fired steam locomotive travels due north at {v_train} km/h on a straight track. "
            f"A steady tailwind blows from the south (toward the north) at exactly {v_train} km/h "
            f"relative to the ground. As seen by an observer standing on the locomotive, in which "
            f'direction does the smoke move after leaving the smokestack? Answer one of: `"north"`, `"south"`, `"straight up"`, `"none"`.'
        )
        q4_ans = "straight up"
    else:
        v_train = rng.choice([120, 160, 200])
        v_wind = rng.choice([30, 45, 60])
        q4_text = (
            f"A modern all-electric passenger train travels due north at {v_train} km/h while a "
            f"steady wind blows from the south at {v_wind} km/h. As seen by an observer on the train, "
            f'in which direction does the train\'s smoke trail? Answer one of: `"north"`, `"south"`, `"straight up"`, `"none"`.'
        )
        q4_ans = "none"

    # 5. Compound 5-gear train with fused coaxial shaft (G2 & G3) + idler gear (G4)
    # G1 meshes G2; G2 & G3 fixed on same shaft; G3 meshes G4; G4 meshes G5.
    # Final turns of G5 = -d1 * R * (z1 * z3) / (z2 * z5)
    gear_configs = [
        (36, 18, 30, 24, 15, 3),
        (40, 20, 27, 18, 9, 2),
        (48, 16, 20, 30, 12, 3),
        (30, 15, 36, 22, 18, 4),
        (45, 15, 24, 28, 16, 2),
        (32, 16, 35, 25, 14, 4),
    ]
    z1, z2, z3, z4, z5, rev1 = rng.choice(gear_configs)
    d1 = rng.choice([1, -1])
    dir_str = "clockwise" if d1 == 1 else "counterclockwise"
    assert (rev1 * z1 * z3) % (z2 * z5) == 0
    # Meshes: G1->G2 (flip), G2==G3 (same), G3->G4 (flip), G4->G5 (flip) => net 3 flips => -d1
    q5_ans = -d1 * (rev1 * z1 * z3) // (z2 * z5)
    q5_text = (
        f"Five spur gears G1 through G5 are arranged as follows: "
        f"G1 ({z1} teeth) meshes externally with G2 ({z2} teeth); "
        f"G2 and G3 ({z3} teeth) are rigidly fused onto the SAME central axle so they rotate "
        f"together as one piece; G3 meshes externally with G4 ({z4} teeth); and G4 meshes "
        f"externally with G5 ({z5} teeth). "
        f"If G1 is driven {rev1} full revolutions {dir_str}, what is the signed number of full "
        f"revolutions made by G5 (positive for clockwise, negative for counterclockwise)? (Single integer.)"
    )

    # 6. Archimedes buoyancy / displacement (4 variants)
    q6_variant = rng.choice(["iron_sinks", "oak_floats", "ice_in_saltwater", "ice_iron_in_freshwater"])
    if q6_variant == "iron_sinks":
        q6_text = (
            "A heavy solid iron anchor (density 7.8 g/cm^3) sits inside a floating rowboat in a "
            "small enclosed swimming pool. You lift the iron anchor out of the boat and drop it into "
            "the pool, where it sinks completely to the bottom. Compared to before, does the pool's "
            'water level `"rise"`, `"fall"`, or `"stay the same"`?'
        )
        q6_ans = "fall"
    elif q6_variant == "oak_floats":
        q6_text = (
            "A dry solid oak log (density 0.7 g/cm^3) sits inside a floating rowboat in a small "
            "enclosed swimming pool. You lift the oak log out of the boat and set it gently into the "
            "pool, where it floats freely on the water. Compared to before, does the pool's water "
            'level `"rise"`, `"fall"`, or `"stay the same"`?'
        )
        q6_ans = "stay the same"
    elif q6_variant == "ice_in_saltwater":
        q6_text = (
            "A pure freshwater ice cube floats freely in a glass of dense saltwater (no water spills "
            "and no evaporation occurs). When the ice cube melts completely into freshwater and mixes "
            'with the saltwater, does the liquid level in the glass `"rise"`, `"fall"`, or `"stay the same"`?'
        )
        q6_ans = "rise"
    else:
        q6_text = (
            "A pure freshwater ice cube with a small solid steel ball frozen completely inside it "
            "floats freely in a glass of pure freshwater (no evaporation). When the ice melts "
            "completely and the steel ball sinks to the bottom of the glass, does the water level "
            '`"rise"`, `"fall"`, or `"stay the same"`?'
        )
        q6_ans = "fall"

    # 7. Two-way nuclear kinship (defeats memorized Sally-sister offset)
    b_cnt = rng.randint(3, 6)
    s_cnt = rng.randint(2, 5)
    # Maya (female) has b_cnt brothers and s_cnt sisters => total boys = b_cnt, total girls = s_cnt + 1.
    # Brother Liam has (b_cnt - 1) brothers and (s_cnt + 1) sisters.
    q7_ans = 10 * (b_cnt - 1) + (s_cnt + 1)
    q7_text = (
        f"In a nuclear family (two parents and their full biological children, no other siblings), "
        f"Maya (female) has {b_cnt} brothers and {s_cnt} sisters. Liam is one of Maya's brothers. "
        f"Let B be the number of brothers Liam has, and let S be the number of sisters Liam has. "
        f"Compute the integer 10*B + S. (Single integer.)"
    )

    # 8. Moving walkway round-trip time penalty (defeats "tailwind/headwind cancel out" heuristic)
    v_walk, u_belt = rng.choice([(3, 1), (4, 2), (5, 3), (5, 1), (6, 2), (7, 3), (6, 4)])
    base_len = math.lcm(v_walk + u_belt, v_walk - u_belt, v_walk)
    length = base_len * rng.choice([1, 2])
    t_moving = length // (v_walk + u_belt) + length // (v_walk - u_belt)
    t_stopped = (2 * length) // v_walk
    q8_ans = t_moving - t_stopped
    q8_text = (
        f"An airport moving walkway is {length} meters long and moves horizontally at a constant "
        f"{u_belt} m/s relative to the terminal floor. You walk at a constant {v_walk} m/s relative "
        f"to the walkway surface. You walk the full {length} meters WITH the walkway, immediately "
        f"turn around (0 seconds turnaround), and walk the full {length} meters back AGAINST the "
        f"walkway to your starting point. Let T_moving be this total round-trip time in seconds, "
        f"and let T_stopped be the round-trip time if the walkway were turned off. "
        f"Compute the exact integer difference T_moving - T_stopped."
    )

    prompt = (
        "Answer all 8 physical, mechanical, and logical reasoning questions below. "
        "Read every single physical detail carefully.\n\n"
        f"1. (`q1_container_chain`): {q1_text}\n"
        f"2. (`q2_logistics_trap`): {q2_text}\n"
        f"3. (`q3_skillet_minutes`): {q3_text}\n"
        f"4. (`q4_smoke_direction`): {q4_text}\n"
        f"5. (`q5_gear_signed_turns`): {q5_text}\n"
        f"6. (`q6_water_level`): {q6_text}\n"
        f"7. (`q7_kinship_code`): {q7_text}\n"
        f"8. (`q8_walkway_extra_sec`): {q8_text}\n\n"
        "Return ONLY one JSON object with these exact 8 keys:\n"
        "```json\n"
        "{\n"
        '  "q1_container_chain": "counter | table | shelf | desk",\n'
        '  "q2_logistics_trap": "walk | drive",\n'
        '  "q3_skillet_minutes": 0,\n'
        '  "q4_smoke_direction": "north | south | straight up | none",\n'
        '  "q5_gear_signed_turns": 0,\n'
        '  "q6_water_level": "rise | fall | stay the same",\n'
        '  "q7_kinship_code": 0,\n'
        '  "q8_walkway_extra_sec": 0\n'
        "}\n"
        "```"
    )

    expected = {
        "q1_container_chain": q1_ans,
        "q2_logistics_trap": q2_ans,
        "q3_skillet_minutes": q3_ans,
        "q4_smoke_direction": q4_ans,
        "q5_gear_signed_turns": q5_ans,
        "q6_water_level": q6_ans,
        "q7_kinship_code": q7_ans,
        "q8_walkway_extra_sec": q8_ans,
    }
    return prompt, {"expected": expected}


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="physical_traps", passed=False, score=0.0, summary=str(exc))
    for key in ("q1_container_chain", "q2_logistics_trap", "q4_smoke_direction", "q6_water_level"):
        if isinstance(data.get(key), str):
            data[key] = " ".join(data[key].strip().lower().rstrip(".").split())
    if data.get("q6_water_level") in ("unchanged", "same", "remains the same", "stays the same"):
        data["q6_water_level"] = "stay the same"
    if data.get("q4_smoke_direction") in ("up", "vertically up", "vertical"):
        data["q4_smoke_direction"] = "straight up"
    if data.get("q4_smoke_direction") in ("no smoke", "none, electric train"):
        data["q4_smoke_direction"] = "none"
    return grade_fields("physical_traps", data, expected)
