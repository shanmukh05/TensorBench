from __future__ import annotations

import re
from itertools import product
from random import Random
from typing import Any, Callable

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult

AGENTS = ("A", "B", "C", "D", "E")
TYPES = ("Knight", "Knave", "Alternator")
TYPE_VAL = {"Knight": 1, "Knave": 2, "Alternator": 3}
ALL_ASSIGN = list(product(TYPES, repeat=5))

ELEMENTS: dict[int, str] = {
    1: "H", 2: "HE", 3: "LI", 4: "BE", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "NE",
    11: "NA", 12: "MG", 13: "AL", 14: "SI", 15: "P", 16: "S", 17: "CL", 18: "AR", 19: "K", 20: "CA",
    21: "SC", 22: "TI", 23: "V", 24: "CR", 25: "MN", 26: "FE", 27: "CO", 28: "NI", 29: "CU", 30: "ZN",
    31: "GA", 32: "GE", 33: "AS", 34: "SE", 35: "BR", 36: "KR", 37: "RB", 38: "SR", 39: "Y", 40: "ZR",
    41: "NB", 42: "MO", 43: "TC", 44: "RU", 45: "RH", 46: "PD", 47: "AG", 48: "CD", 49: "IN", 50: "SN",
    51: "SB", 52: "TE", 53: "I", 54: "XE", 55: "CS", 56: "BA", 57: "LA", 58: "CE", 59: "PR", 60: "ND",
    61: "PM", 62: "SM", 63: "EU", 64: "GD", 65: "TB", 66: "DY", 67: "HO", 68: "ER", 69: "TM", 70: "YB",
    71: "LU", 72: "HF", 73: "TA", 74: "W", 75: "RE", 76: "OS", 77: "IR", 78: "PT", 79: "AU", 80: "HG",
    81: "TL", 82: "PB", 83: "BI", 84: "PO", 85: "AT", 86: "RN", 87: "FR", 88: "RA", 89: "AC", 90: "TH",
    91: "PA", 92: "U",
}
SYM_TO_Z = {v: k for k, v in ELEMENTS.items()}

WORD_BANK = [
    "AGATE", "ALDER", "ALPHA", "AMBER", "ANCHOR", "ANGLE", "ASPEN", "ASTER", "AXIOM",
    "BASIS", "BEACON", "BIRCH", "BISON", "BOUND", "BRIDGE", "CANYON", "CARBON", "CEDAR",
    "CHAIN", "CIPHER", "CLOCK", "CLOUD", "COBALT", "COMET", "COPPER", "CORAL", "CRANE",
    "CROWN", "CURVE", "CYPRESS", "DAISY", "DELTA", "DOMAIN", "EBONY", "FALCON", "FIELD",
    "FROST", "GAMMA", "GLASS", "GRAPH", "GROUP", "HARBOR", "HERON", "HYENA", "IVORY",
    "KAPPA", "KERNEL", "KOALA", "LEMUR", "LEVER", "LILAC", "LIMIT", "LOGIC", "MAPLE",
    "MOOSE", "NEXUS", "OMEGA", "OPTIC", "PANDA", "POPPY", "PRIME", "PRISM", "RADAR",
    "RIVER", "SIGMA", "SIGNAL", "SILVER", "SOLVER", "STEEL", "SWIFT", "THETA", "TULIP",
    "WHEEL",
]


def _caesar(word: str, shift: int) -> str:
    return "".join(chr((ord(c) - 65 + shift) % 26 + 65) for c in word)


def _encode_elements(word: str) -> list[int] | None:
    n = len(word)
    dp: list[list[int] | None] = [None] * (n + 1)
    dp[0] = []
    for i in range(n):
        if dp[i] is None:
            continue
        for step in (2, 1):
            if i + step <= n:
                chunk = word[i : i + step]
                if chunk in SYM_TO_Z and dp[i + step] is None:
                    dp[i + step] = dp[i] + [SYM_TO_Z[chunk]]
    return dp[n]


def _build_clauses() -> list[tuple[str, Callable[[dict[str, str]], bool]]]:
    clauses: list[tuple[str, Callable[[dict[str, str]], bool]]] = []
    for t in TYPES:
        for k in (1, 2, 3):
            verb = "is a" if k == 1 else "are"
            noun = t if k == 1 else f"{t}s"
            clauses.append((
                f"Exactly {k} of the five islanders {verb} {noun}.",
                lambda a, t=t, k=k: sum(1 for v in a.values() if v == t) == k,
            ))
    for i in range(5):
        for j in range(i + 1, 5):
            x, y = AGENTS[i], AGENTS[j]
            clauses.append((f"{x} and {y} are of the SAME type.", lambda a, x=x, y=y: a[x] == a[y]))
            clauses.append((f"{x} and {y} are of DIFFERENT types.", lambda a, x=x, y=y: a[x] != a[y]))
            for t1 in TYPES:
                for t2 in TYPES:
                    a1 = "an" if t1 == "Alternator" else "a"
                    a2 = "an" if t2 == "Alternator" else "a"
                    clauses.append((
                        f"{x} is {a1} {t1} if and only if {y} is {a2} {t2}.",
                        lambda a, x=x, y=y, t1=t1, t2=t2: (a[x] == t1) == (a[y] == t2),
                    ))
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            x, y = AGENTS[i], AGENTS[j]
            for t1 in TYPES:
                for t2 in TYPES:
                    a1 = "an" if t1 == "Alternator" else "a"
                    a2 = "an" if t2 == "Alternator" else "a"
                    clauses.append((
                        f"If {x} is {a1} {t1}, then {y} is {a2} {t2}.",
                        lambda a, x=x, y=y, t1=t1, t2=t2: (a[x] != t1) or (a[y] == t2),
                    ))
    clauses.append((
        "There are strictly more Knights than Knaves.",
        lambda a: sum(v == "Knight" for v in a.values()) > sum(v == "Knave" for v in a.values()),
    ))
    clauses.append((
        "There are strictly more Knaves than Knights.",
        lambda a: sum(v == "Knave" for v in a.values()) > sum(v == "Knight" for v in a.values()),
    ))
    clauses.append((
        "There are strictly more Alternators than Knights.",
        lambda a: sum(v == "Alternator" for v in a.values()) > sum(v == "Knight" for v in a.values()),
    ))
    clauses.append((
        "The number of Knights equals the number of Knaves.",
        lambda a: sum(v == "Knight" for v in a.values()) == sum(v == "Knave" for v in a.values()),
    ))
    return clauses


ALL_CLAUSES = _build_clauses()


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 404)
    valid_targets = [dict(zip(AGENTS, tup)) for tup in ALL_ASSIGN if len(set(tup)) == 3]

    target: dict[str, str] | None = None
    stmts: dict[str, tuple[tuple[str, Callable], tuple[str, Callable]]] = {}
    for _ in range(300):
        cand = rng.choice(valid_targets)
        true_c = [c for c in ALL_CLAUSES if c[1](cand)]
        false_c = [c for c in ALL_CLAUSES if not c[1](cand)]
        rng.shuffle(true_c)
        rng.shuffle(false_c)
        ti = fi = 0
        cand_stmts: dict[str, tuple[tuple[str, Callable], tuple[str, Callable]]] = {}
        for ag in AGENTS:
            tp = cand[ag]
            if tp == "Knight":
                cand_stmts[ag] = (true_c[ti], true_c[ti + 1])
                ti += 2
            elif tp == "Knave":
                cand_stmts[ag] = (false_c[fi], false_c[fi + 1])
                fi += 2
            else:
                if rng.choice([True, False]):
                    cand_stmts[ag] = (true_c[ti], false_c[fi])
                else:
                    cand_stmts[ag] = (false_c[fi], true_c[ti])
                ti += 1
                fi += 1
        # Prove exact uniqueness across all 3^5 = 243 assignments!
        sols = []
        for tup in ALL_ASSIGN:
            a = dict(zip(AGENTS, tup))
            ok = True
            for ag in AGENTS:
                v1 = cand_stmts[ag][0][1](a)
                v2 = cand_stmts[ag][1][1](a)
                tp = a[ag]
                if (tp == "Knight" and not (v1 and v2)) or (
                    tp == "Knave" and not (not v1 and not v2)
                ) or (tp == "Alternator" and not (v1 != v2)):
                    ok = False
                    break
            if ok:
                sols.append(a)
                if len(sols) > 1:
                    break
        if len(sols) == 1:
            target = cand
            stmts = cand_stmts
            break

    if target is None:
        raise RuntimeError("Failed to generate unique 5-agent deduction puzzle")

    vals = [TYPE_VAL[target[ag]] for ag in AGENTS]
    # Shift in 1..10 derived strictly from Part A
    weighted_sum = sum((i + 1) * vals[i] for i in range(5))
    caesar_shift = (weighted_sum % 10) + 1
    mask_mult = rng.choice([3, 4, 5])

    spellable = [w for w in WORD_BANK if _encode_elements(_caesar(w, caesar_shift)) is not None]
    w1, w2 = rng.sample(spellable, 2)
    z1 = _encode_elements(_caesar(w1, caesar_shift))
    z2 = _encode_elements(_caesar(w2, caesar_shift))
    assert z1 is not None and z2 is not None

    # Double check round-trip decoding!
    assert "".join(ELEMENTS[z] for z in z1) == _caesar(w1, caesar_shift)
    assert "".join(ELEMENTS[z] for z in z2) == _caesar(w2, caesar_shift)
    assert _caesar("".join(ELEMENTS[z] for z in z1), -caesar_shift) == w1
    assert _caesar("".join(ELEMENTS[z] for z in z2), -caesar_shift) == w2

    masked1 = [z + mask_mult * vals[i % 5] for i, z in enumerate(z1)]
    masked2 = [z + mask_mult * vals[i % 5] for i, z in enumerate(z2)]

    stmt_lines = "\n".join(
        f'- **{ag}** says:\n  1. "{stmts[ag][0][0]}"\n  2. "{stmts[ag][1][0]}"'
        for ag in AGENTS
    )

    prompt = f"""Solve Part A first, then use the key derived from Part A to decode Part B.

**Part A — Five-Agent Multi-Type Deduction:**
Five islanders (`A`, `B`, `C`, `D`, `E`) are each one of three types:
- `Knight`: BOTH of their statements are True.
- `Knave`: BOTH of their statements are False.
- `Alternator`: EXACTLY ONE of their two statements is True and the other is False.

Here are their statements:
{stmt_lines}

There is a unique assignment of types to `(A, B, C, D, E)` consistent with all ten statements.

**Part B — Keyed Periodic-Table + Caesar Cipher:**
Assign numeric values to your Part A solution:
`val(Knight) = 1`, `val(Knave) = 2`, `val(Alternator) = 3`.
Let `[v0, v1, v2, v3, v4] = [val(A), val(B), val(C), val(D), val(E)]`.

Compute the Caesar shift:
`caesar_shift = ((1*v0 + 2*v1 + 3*v2 + 4*v3 + 5*v4) mod 10) + 1`.

Now decode the two masked integer sequences below independently (each sequence starts at index `i = 0`):
- **Word 1**: `{" ".join(map(str, masked1))}`
- **Word 2**: `{" ".join(map(str, masked2))}`

Decoding procedure for EACH word:
1. For each 0-based position `i`, recover the atomic number `Z_i = M_i - {mask_mult} * v_(i mod 5)`.
2. Convert each `Z_i` to its standard IUPAC chemical element symbol (1 or 2 uppercase letters) and concatenate them in order.
3. Shift every letter of the concatenated string **backward** by `caesar_shift` positions in the English alphabet `A..Z` (wrapping around `A -> Z`) to reveal the English word.

Return ONLY one JSON object with these exact keys:
```json
{{
  "A": "Knight | Knave | Alternator",
  "B": "Knight | Knave | Alternator",
  "C": "Knight | Knave | Alternator",
  "D": "Knight | Knave | Alternator",
  "E": "Knight | Knave | Alternator",
  "caesar_shift": 0,
  "decoded_phrase": "WORD1 WORD2"
}}
```"""

    expected = {
        "A": target["A"],
        "B": target["B"],
        "C": target["C"],
        "D": target["D"],
        "E": target["E"],
        "caesar_shift": caesar_shift,
        "decoded_phrase": f"{w1} {w2}",
    }
    return prompt, {"expected": expected}


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    expected = (context or {}).get("expected") or build_prompt(seed=0)[1]["expected"]
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="knights_cipher", passed=False, score=0.0, summary=str(exc))
    for ag in AGENTS:
        if isinstance(data.get(ag), str):
            norm = data[ag].strip().lower()
            if norm in ("knight", "knave", "alternator"):
                data[ag] = norm.capitalize()
    if isinstance(data.get("decoded_phrase"), str):
        data["decoded_phrase"] = re.sub(r"\s+", " ", data["decoded_phrase"].strip().upper())
    return grade_fields("knights_cipher", data, expected)
