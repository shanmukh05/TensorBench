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


def _check_all_mini_syntax(source: str) -> list[str]:
    errs: list[str] = []
    pairs = {"[": "]", "<": ">", "{": "}", "(": ")"}
    closers = set(pairs.values())
    for m in re.finditer(r"""\b(?:s|sound|note|n|chord)\s*\(\s*(["'`])((?:\\.|(?!\1).)*?)\1""", source, re.S):
        q, s = m.group(1), m.group(2)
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
        if q == '"' and "'" in s:
            errs.append(f"Stray single quote inside double-quoted mini-notation: {s[:50]!r}")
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
    mini_errs = list(base.details.get("mini_notation_errors", [])) + _check_all_mini_syntax(source)
    mini_ok = len(mini_errs) == 0
    has_api = bool(base.details.get("uses_strudel_primitives"))

    # Leftover planted bug signatures
    no_typos = not bool(re.search(r"\b(?:lpff|delai|outtro)\b|\.\.room", source))

    # Tempo = 124 BPM
    bpm = _detect_bpm(source)
    bpm_ok = bpm is not None and abs(bpm - 124.0) <= 0.6

    # Gain staging check: all numeric literal gains strictly in (0, 1.0]
    gain_vals = [float(x) for x in re.findall(r"\.gain\s*\(\s*([+-]?\d+(?:\.\d+)?)\s*\)", source)]
    for pat in re.findall(r"""\.gain\s*\(\s*["'`]([^"'`]*)["'`]\s*\)""", source):
        gain_vals.extend(float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", pat))
    safe_gains = ("gain" in call_names) and all(0.0 < g <= 1.0 for g in gain_vals)

    # Transposition check: F minor -> A minor
    leftover_flats = re.findall(r"\b(?:ab|bb|db|eb)[1-6]\b", source, re.I)
    no_f_minor_flats = len(leftover_flats) == 0
    has_a_minor_bass = bool(re.search(r"\ba[12]\b", source, re.I))
    has_a_minor_upper = bool(
        re.search(r"\ba[345]\b", source, re.I) or re.search(r"""["'`]a:minor["'`]""", source, re.I)
    )
    transposed_a_minor = no_f_minor_flats and has_a_minor_bass and has_a_minor_upper

    # 3-section arrange(...) preserved + all referenced identifiers declared
    declared_vars = set(re.findall(r"\b(?:const|let|var)\s+([a-zA-Z_$][\w$]*)\b", calls_only))
    arrange_args = _extract_balanced_call_arg(source, "arrange")
    arrange_ok = False
    undefined_arrange_refs: list[str] = []
    for arg_str in arrange_args:
        tuples = re.findall(r"\[\s*\d+(?:\.\d+)?\s*,\s*([a-zA-Z_$][\w$]*)\s*\]", arg_str)
        # Also count inline tuples like [4, stack(...)]
        all_tuple_starts = re.findall(r"\[\s*\d+(?:\.\d+)?\s*,", arg_str)
        if len(all_tuple_starts) >= 3:
            arrange_ok = True
        for ref in tuples:
            if ref not in declared_vars:
                undefined_arrange_refs.append(ref)
    arrange_vars_defined = arrange_ok and len(undefined_arrange_refs) == 0

    # Added A minor extended chord pad + lpf + room
    has_chord_pad = (
        bool(
            re.search(r"\bchord\s*\([^)]*(?:Am|Fmaj|Dm|Em)", source, re.I)
            or re.search(r"\[[^\]]*[a-g][2-5]\s*,\s*[a-g][2-5]\s*,\s*[a-g][2-5]", source, re.I)
        )
        and "lpf" in call_names
        and "room" in call_names
    )

    # Added Euclidean + stereo counter-melody/arpeggio
    has_euclid = "euclid" in call_names or bool(
        re.search(r"""["'`][^"'`]*\(\s*\d+\s*,\s*\d+(?:\s*,\s*\d+)?\s*\)[^"'`]*["'`]""", source)
    )
    # Require >= 2 Euclidean uses (fixed hi-hat + new counter-melody) OR explicit .euclid(...) + stereo
    euclid_count = len(re.findall(r"\beuclid\s*\(", calls_only)) + len(
        re.findall(r"""\(\s*\d+\s*,\s*\d+(?:\s*,\s*-?\d+)?\s*\)""", "".join(m.group(0) for m in re.finditer(r"""(["'`])(?:\\.|(?!\1).)*?\1""", source, re.S)))
    )
    has_stereo_counter = euclid_count >= 2 and bool({"jux", "off"} & call_names)

    checks = {
        "js_syntax_ok": js_ok,
        "strudel_runtime_ok": rt_ok,
        "mini_notation_balanced": mini_ok,
        "uses_strudel_primitives": has_api,
        "all_bug_typos_removed": no_typos,
        "exact_tempo_124bpm": bpm_ok,
        "safe_gain_staging": safe_gains,
        "transposed_to_a_minor_cleanly": transposed_a_minor,
        "three_section_arrange_defined": arrange_vars_defined,
        "added_a_minor_chord_pad": has_chord_pad,
        "added_euclidean_stereo_counter": has_stereo_counter,
        "delay_repaired": "delay" in call_names,
    }

    passed_count = sum(1 for v in checks.values() if v)
    total = len(checks)
    if not js_ok or not rt_ok or not mini_ok or not has_api:
        score = 0.0
    else:
        score = round(passed_count / total, 3)

    passed = all(checks.values())
    failed = [k for k, v in checks.items() if not v]
    notes: list[str] = []
    if leftover_flats:
        notes.append(f"leftover_flats={sorted(set(leftover_flats))}")
    if undefined_arrange_refs:
        notes.append(f"undefined_refs={undefined_arrange_refs}")
    if not safe_gains:
        notes.append(f"gains={gain_vals}")
    if base.details.get("js_error"):
        notes.append(str(base.details["js_error"]))
    if rt_err:
        notes.append(rt_err)
    if mini_errs:
        notes.append(mini_errs[0])

    summary = (
        f"All 8 Strudel bugs repaired, compiled ({rt_events} events), and verified ({total}/{total}, BPM={bpm})."
        if passed
        else f"Failed {len(failed)}/{total}: {', '.join(failed)}" + (f" ({'; '.join(notes)})" if notes else "")
    )
    return VerificationResult(
        verifier="strudel_repair_check",
        passed=passed,
        score=score,
        summary=summary,
        details={
            "checks": checks,
            "detected_bpm": bpm,
            "strudel_event_count": rt_events,
            "strudel_runtime_error": rt_err,
            "leftover_flats": leftover_flats,
            "undefined_arrange_refs": undefined_arrange_refs,
            "gain_values": gain_vals,
            "euclid_count": euclid_count,
            "mini_errors": mini_errs[:5],
        },
    )
