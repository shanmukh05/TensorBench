from __future__ import annotations

import ast
import re
from typing import Any

from harness.evaluators.strudel_check import DRUM_PATTERNS, verify_strudel
from harness.models_schema import VerificationResult

TOKEN_RE = re.compile(r"""(["'`])(?:\\.|(?!\1).)*?\1|//[^\n]*|/\*.*?\*/""", re.S)

FORBIDDEN_TIMBRES = re.compile(
    r"\b(sawtooth|supersaw|square|pulse|distort|crush|coarse|shape)\b",
    re.IGNORECASE,
)


def _strip_comments(code: str) -> str:
    return TOKEN_RE.sub(lambda m: m.group(0) if m.group(1) else " ", code)


def _strip_comments_and_strings(code: str) -> str:
    return TOKEN_RE.sub(" ", code)


def _safe_eval_expr(expr: str, env: dict[str, float]) -> float | None:
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        return None

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            v = _ev(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
        if isinstance(node, ast.BinOp):
            a, b = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div) and b != 0:
                return a / b
        raise ValueError("unsupported")

    try:
        return _ev(tree)
    except Exception:
        return None


def _extract_balanced_call_arg(code: str, func_name: str) -> list[str]:
    out: list[str] = []
    for m in re.finditer(rf"\b{func_name}\s*\(", code):
        idx = m.end()
        depth = 1
        start = idx
        while idx < len(code) and depth > 0:
            ch = code[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            idx += 1
        if depth == 0:
            out.append(code[start : idx - 1].strip())
    return out


def _detect_bpm(source_no_comments: str) -> float | None:
    env: dict[str, float] = {}
    for m in re.finditer(r"\b(?:const|let|var)\s+([a-zA-Z_$][\w$]*)\s*=\s*([0-9.+\-*/()\s]+)", source_no_comments):
        val = _safe_eval_expr(m.group(2), env)
        if val is not None:
            env[m.group(1)] = val
    for arg in _extract_balanced_call_arg(source_no_comments, "setcpm"):
        val = _safe_eval_expr(arg, env)
        if val is not None:
            return round(val * 4.0, 2)
    for arg in _extract_balanced_call_arg(source_no_comments, "setcps"):
        val = _safe_eval_expr(arg, env)
        if val is not None:
            return round(val * 240.0, 2)
    return None


def _extract_euclidean_pairs(source: str) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    # .euclid(k, n[, rot])
    for k, n in re.findall(r"\beuclid\s*\(\s*(\d+)\s*,\s*(\d+)", source):
        pairs.add((int(k), int(n)))
    # Mini-notation (k, n[, rot]) inside quoted strings
    for _, s in re.findall(r"""(["'`])((?:\\.|(?!\1).)*?)\1""", source, re.S):
        for k, n in re.findall(r"\(\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*-?\d+)?\s*\)", s):
            pairs.add((int(k), int(n)))
    return pairs


def verify(artifact: str = "", **_: Any) -> VerificationResult:
    code = (artifact or "").strip()
    base = verify_strudel(code, contract={"forbid_drums": True})
    if base.verifier == "task_verify_error":
        return base

    source = _strip_comments(code)
    calls_only = _strip_comments_and_strings(code)
    call_names = set(re.findall(r"\b([a-zA-Z_$][\w$]*)\s*\(", calls_only))

    js_ok = bool(base.details.get("js_syntax_ok"))
    rt_ok = bool(base.details.get("strudel_runtime_ok"))
    rt_err = str(base.details.get("strudel_runtime_error") or "")
    rt_events = int(base.details.get("strudel_event_count") or 0)
    mini_ok = bool(base.details.get("mini_notation_balanced"))
    has_api = bool(base.details.get("uses_strudel_primitives"))

    # Zero-tolerance negative checks on FULL raw code (including comments & variable names)
    drum_hits = sorted(set(DRUM_PATTERNS.findall(code)))
    no_drums = len(drum_hits) == 0

    timbre_hits = sorted(set(m.lower() for m in FORBIDDEN_TIMBRES.findall(code)))
    no_harsh_timbres = len(timbre_hits) == 0

    bpm = _detect_bpm(source)
    bpm_ok = bpm is not None and abs(bpm - 108.0) <= 0.6

    # Modal key & modulation check
    has_d_dorian = bool(re.search(r"""scale\s*\(\s*["'`]D:dorian["'`]""", source, re.I))
    has_second_mode = bool(
        re.search(r"""scale\s*\(\s*["'`](?:A:aeolian|G:mixolydian|F:lydian)["'`]""", source, re.I)
    )

    # Dual Euclidean polyrhythms with different step counts (denominators)
    euclid_pairs = _extract_euclidean_pairs(source)
    distinct_denoms = {n for k, n in euclid_pairs if 1 <= k < n}
    dual_polyrhythm = len(euclid_pairs) >= 2 and len(distinct_denoms) >= 2

    # 4+ layered voices in stack
    melodic_voices = len(re.findall(r"\b(?:note|n|chord)\s*\(", calls_only))
    has_4_layers = "stack" in call_names and melodic_voices >= 4

    # Both slow & fast + stereo phasing
    has_slow_and_fast = "slow" in call_names and "fast" in call_names
    has_stereo_phase = bool({"jux", "off", "pan"} & call_names)

    # Spectral modulation + spatial FX
    has_lpf_mod = "lpf" in call_names and "range" in call_names
    has_space_fx = "room" in call_names and "delay" in call_names

    checks = {
        "js_syntax_ok": js_ok,
        "strudel_runtime_ok": rt_ok,
        "mini_notation_balanced": mini_ok,
        "uses_strudel_primitives": has_api,
        "zero_drums_enforced": no_drums,
        "zero_harsh_timbres_enforced": no_harsh_timbres,
        "exact_tempo_108bpm": bpm_ok,
        "d_dorian_plus_modal_shift": has_d_dorian and has_second_mode,
        "dual_euclidean_different_meters": dual_polyrhythm,
        "stack_with_4plus_voices": has_4_layers,
        "both_slow_and_fast": has_slow_and_fast,
        "stereo_or_canon_phasing": has_stereo_phase,
        "modulated_lpf": has_lpf_mod,
        "room_and_delay_fx": has_space_fx,
    }

    passed_count = sum(1 for v in checks.values() if v)
    total = len(checks)
    # Zero tolerance on syntax, Strudel runtime compilation, mini-notation, drums, or harsh timbres
    if not (js_ok and rt_ok and mini_ok and has_api and no_drums and no_harsh_timbres):
        score = 0.0
    else:
        score = round(passed_count / total, 3)

    passed = all(checks.values())
    failed = [k for k, v in checks.items() if not v]
    extra_notes: list[str] = []
    if drum_hits:
        extra_notes.append(f"drums={drum_hits}")
    if timbre_hits:
        extra_notes.append(f"harsh={timbre_hits}")
    if base.details.get("js_error"):
        extra_notes.append(str(base.details["js_error"]))
    if rt_err:
        extra_notes.append(rt_err)

    summary = (
        f"Zero-drum modal polyrhythm compiled ({rt_events} events) and passed all {total}/{total} checks (BPM={bpm}, euclid={sorted(euclid_pairs)})."
        if passed
        else f"Failed {len(failed)}/{total}: {', '.join(failed)}" + (f" ({'; '.join(extra_notes)})" if extra_notes else "")
    )
    return VerificationResult(
        verifier="strudel_nodrums_check",
        passed=passed,
        score=score,
        summary=summary,
        details={
            "checks": checks,
            "detected_bpm": bpm,
            "strudel_event_count": rt_events,
            "strudel_runtime_error": rt_err,
            "drum_hits": drum_hits,
            "harsh_timbre_hits": timbre_hits,
            "euclidean_pairs": sorted(euclid_pairs),
            "melodic_voices": melodic_voices,
        },
    )
