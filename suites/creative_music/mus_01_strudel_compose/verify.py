from __future__ import annotations

import ast
import re
from typing import Any

from harness.evaluators.strudel_check import verify_strudel
from harness.models_schema import VerificationResult

TOKEN_RE = re.compile(r"""(["'`])(?:\\.|(?!\1).)*?\1|//[^\n]*|/\*.*?\*/""", re.S)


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


def _check_all_mini_parens(source: str) -> list[str]:
    errs: list[str] = []
    pairs = {"[": "]", "<": ">", "{": "}", "(": ")"}
    closers = set(pairs.values())
    for m in re.finditer(r"""\b(?:s|sound|note|n|chord)\s*\(\s*(["'`])((?:\\.|(?!\1).)*?)\1""", source, re.S):
        s = m.group(2)
        stack: list[str] = []
        for ch in s:
            if ch in pairs:
                stack.append(pairs[ch])
            elif ch in closers:
                if not stack or stack[-1] != ch:
                    errs.append(f"Unbalanced '{ch}' in mini-notation: {s[:50]!r}")
                    break
                stack.pop()
        if stack:
            errs.append(f"Unclosed {stack} in mini-notation: {s[:50]!r}")
        if re.search(r"\(\s*\d+\s*,\s*\d+\s*,\s*\)", s):
            errs.append(f"Trailing comma in Euclidean mini-notation: {s[:50]!r}")
    return errs


def verify(artifact: str = "", **_: Any) -> VerificationResult:
    code = (artifact or "").strip()
    base = verify_strudel(code)
    if base.verifier == "task_verify_error":
        return base

    source = _strip_comments(code)
    calls_only = _strip_comments_and_strings(code)
    call_names = set(re.findall(r"\b([a-zA-Z_$][\w$]*)\s*\(", calls_only))

    js_ok = bool(base.details.get("js_syntax_ok"))
    rt_ok = bool(base.details.get("strudel_runtime_ok"))
    rt_err = str(base.details.get("strudel_runtime_error") or "")
    rt_events = int(base.details.get("strudel_event_count") or 0)
    mini_errs = list(base.details.get("mini_notation_errors", [])) + _check_all_mini_parens(source)
    mini_ok = len(mini_errs) == 0
    has_api = bool(base.details.get("uses_strudel_primitives"))

    bpm = _detect_bpm(source)
    bpm_ok = bpm is not None and abs(bpm - 84.0) <= 0.6

    # Macro arrangement (arrange / cat / slowcat with >= 3 sections or top-level args)
    macro_ok = False
    for fn in ("arrange", "cat", "slowcat"):
        for arg_str in _extract_balanced_call_arg(source, fn):
            # Count top-level comma-separated entries
            depth = 0
            in_q: str | None = None
            parts = 1
            for i, ch in enumerate(arg_str):
                if in_q:
                    if ch == in_q and (i == 0 or arg_str[i - 1] != "\\"):
                        in_q = None
                elif ch in "\"'`":
                    in_q = ch
                elif ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                elif ch == "," and depth == 0:
                    parts += 1
            if parts >= 3:
                macro_ok = True
                break

    # Layered stack + >= 5 distinct voice primitives
    voice_calls = len(re.findall(r"\b(?:note|n|chord|s|sound)\s*\(", calls_only))
    has_stack_voices = "stack" in call_names and voice_calls >= 5

    # Swung drums with patterned dynamics
    has_drum_kit = all(
        bool(re.search(rf"\b{d}\b", source, re.I)) for d in ("bd", "sd", "hh")
    )
    has_swing = bool({"swing", "swingBy"} & call_names)
    has_dynamic_vel = bool(
        re.search(r"""\.(?:gain|velocity)\s*\(\s*["'`][^"'`]*\s+[^"'`]*["'`]""", source)
        or re.search(r"""\.(?:gain|velocity)\s*\(\s*(?:sine|cosine|perlin|rand|tri|saw)\b""", source)
    )

    # Extended jazz harmony + modulated LPF
    has_extended_chords = bool(
        re.search(r"\bchord\s*\([^)]*(?:m7|maj7|m9|maj9|9|11|13|7)", source, re.I)
        or re.search(r"\[[^\]]*[a-g][#b]?[2-5]\s*,\s*[a-g][#b]?[2-5]\s*,\s*[a-g][#b]?[2-5]", source, re.I)
        or re.search(r"""["'`][^"'`]*(?:m7|maj7|m9|maj9|7|9|13)[^"'`]*["'`]""", source, re.I)
    )
    has_mod_lpf = "lpf" in call_names and "range" in call_names

    # Bass register notes (octave 1 or 2)
    has_bass_register = bool(re.search(r"\b[a-g][#b]?[12]\b", source, re.I))

    # Euclidean ghost rhythm
    has_euclid = "euclid" in call_names or bool(
        re.search(r"""["'`][^"'`]*\(\s*\d+\s*,\s*\d+(?:\s*,\s*\d+)?\s*\)[^"'`]*["'`]""", source)
    )

    # Generative / stereo variation + spatial FX
    has_variation = bool({"sometimes", "rarely", "often", "every", "jux", "off", "degradeBy", "sometimesBy"} & call_names)
    has_space_fx = "room" in call_names and "delay" in call_names

    # No external http(s) URLs & safe gain staging
    no_external_urls = not bool(re.search(r"https?://", source, re.I))
    gain_vals = [float(x) for x in re.findall(r"\.gain\s*\(\s*(\d+(?:\.\d+)?)\s*\)", source)]
    safe_gains = all(0.0 < g <= 1.0 for g in gain_vals)

    checks = {
        "js_syntax_ok": js_ok,
        "strudel_runtime_ok": rt_ok,
        "mini_notation_balanced": mini_ok,
        "uses_strudel_primitives": has_api,
        "exact_tempo_84bpm": bpm_ok,
        "multi_section_arrangement": macro_ok,
        "stack_with_5plus_voices": has_stack_voices,
        "swung_drums_with_dynamics": has_drum_kit and has_swing and has_dynamic_vel,
        "extended_jazz_chords_and_mod_lpf": has_extended_chords and has_mod_lpf,
        "bass_register_present": has_bass_register,
        "euclidean_ghost_rhythm": has_euclid,
        "generative_or_stereo_variation": has_variation,
        "spatial_room_and_delay": has_space_fx,
        "no_external_urls": no_external_urls,
        "safe_gain_staging": safe_gains,
    }

    passed_count = sum(1 for v in checks.values() if v)
    total = len(checks)
    if not js_ok or not rt_ok or not mini_ok or not has_api or not no_external_urls:
        score = 0.0
    else:
        score = round(passed_count / total, 3)
    passed = all(checks.values())
    failed = [k for k, v in checks.items() if not v]

    summary = (
        f"Strudel jazz-hop suite compiled ({rt_events} events) and passed all {total}/{total} checks (BPM={bpm}, voices={voice_calls})."
        if passed
        else f"Failed {len(failed)}/{total}: {', '.join(failed)}"
        + (f" | {base.details.get('js_error')}" if base.details.get("js_error") else "")
        + (f" | {rt_err}" if rt_err else "")
        + (f" | {mini_errs[0]}" if mini_errs else "")
    )
    return VerificationResult(
        verifier="strudel_compose_check",
        passed=passed,
        score=score,
        summary=summary,
        details={"checks": checks, "detected_bpm": bpm, "voice_calls": voice_calls, "strudel_event_count": rt_events, "strudel_runtime_error": rt_err, "mini_errors": mini_errs[:5]},
    )
