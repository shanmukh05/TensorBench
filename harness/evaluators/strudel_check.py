"""Strudel music code verifier (Node.js JS syntax check + TuneLM-style request contract checks)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from harness.models_schema import VerificationResult

STRUDEL_EVAL_SCRIPT = Path(__file__).resolve().parent / "strudel_runtime" / "eval_strudel.mjs"

STRUDEL_PRIMITIVES = [
    "note(",
    "s(",
    "sound(",
    "stack(",
    "cat(",
    "seq(",
    "n(",
    "chord(",
    "setcps(",
    "setcpm(",
    "samples(",
    "mini(",
]

DRUM_PATTERNS = re.compile(
    r"\b(bd|sd|hh|cp|oh|ch|rim|lt|mt|ht|cr|rd|perc|kick|snare|hi[- ]?hats?|claps?|drums?|percussion|cymbals?|kicks?|snares?|(?:Roland)?TR[- ]?(?:808|909))\b",
    re.IGNORECASE,
)


def check_js_syntax_node(code: str) -> tuple[bool, str]:
    """Validate JS syntax using Node's `vm.Script` (without executing untrusted code)."""
    helper = (
        "const vm = require('vm');\n"
        "let src = '';\n"
        "process.stdin.on('data', d => src += d);\n"
        "process.stdin.on('end', () => {\n"
        "  try {\n"
        "    new vm.Script(src, { filename: 'pattern.strudel.js' });\n"
        "    process.stdout.write(JSON.stringify({ ok: true }));\n"
        "  } catch (e) {\n"
        "    process.stdout.write(JSON.stringify({ ok: false, error: e.message }));\n"
        "  }\n"
        "});\n"
    )
    try:
        proc = subprocess.run(
            ["node", "-e", helper],
            input=code,
            text=True,
            capture_output=True,
            timeout=10,
        )
        if proc.stdout.strip():
            data = json.loads(proc.stdout.strip())
            return bool(data.get("ok")), str(data.get("error", ""))
        return False, proc.stderr.strip() or "Node syntax check returned no output"
    except FileNotFoundError:
        return False, "Node.js is required for Strudel syntax verification"
    except Exception as exc:
        return False, str(exc)


def check_strudel_runtime(code: str) -> tuple[bool, str, int]:
    """Transpile and evaluate Strudel code against the real @strudel/core + @strudel/mini runtime."""
    node_modules = STRUDEL_EVAL_SCRIPT.parent / "node_modules" / "@strudel" / "core"
    if not STRUDEL_EVAL_SCRIPT.is_file() or not node_modules.exists():
        return False, "Strudel runtime not installed (run npm install in harness/evaluators/strudel_runtime)", 0
    try:
        proc = subprocess.run(
            ["node", str(STRUDEL_EVAL_SCRIPT)],
            input=code,
            text=True,
            capture_output=True,
            timeout=20,
        )
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        for ln in reversed(lines):
            if ln.startswith("{") and ln.endswith("}"):
                data = json.loads(ln)
                return bool(data.get("ok")), str(data.get("error", "")), int(data.get("event_count", 0))
        err = (proc.stderr or proc.stdout or "Strudel runtime returned no output").strip()
        return False, err[:300], 0
    except FileNotFoundError:
        return False, "Node.js is required for Strudel runtime verification", 0
    except subprocess.TimeoutExpired:
        return False, "Strudel runtime evaluation timed out after 20s", 0
    except Exception as exc:
        return False, str(exc), 0


def check_mini_notation_balance(code: str) -> tuple[bool, list[str]]:
    """Check balanced brackets/angles inside quoted Strudel mini-notation strings."""
    errors: list[str] = []
    strings = re.findall(r'(["\'`])((?:\\.|(?!\1).)*?)\1', code, re.DOTALL)
    pairs = {"[": "]", "<": ">", "{": "}", "(": ")"}
    closers = set(pairs.values())
    for idx, (_, s) in enumerate(strings):
        # Only inspect strings that look like mini-notation (contain brackets/spaces/notes)
        if not any(ch in s for ch in "[]<>~*"):
            continue
        stack: list[str] = []
        for ch in s:
            if ch in pairs:
                stack.append(pairs[ch])
            elif ch in closers:
                if not stack or stack[-1] != ch:
                    errors.append(f"Unbalanced '{ch}' in string #{idx + 1}: {s[:60]!r}")
                    break
                stack.pop()
        if stack:
            errors.append(f"Unclosed {stack} in string #{idx + 1}: {s[:60]!r}")
    return len(errors) == 0, errors


def verify_strudel(code: str, contract: dict[str, Any] | None = None) -> VerificationResult:
    """Verify Strudel syntax, mini-notation balance, Strudel API usage, and TuneLM contract rules."""
    contract = contract or {}
    checks: dict[str, Any] = {}
    score_parts: list[float] = []

    if not code or len(code.strip()) < 15:
        return VerificationResult(
            verifier="strudel_check",
            passed=False,
            score=0.0,
            summary="Empty or trivially short Strudel program.",
        )

    js_ok, js_err = check_js_syntax_node(code)
    if js_err.startswith("Node.js is required"):
        return VerificationResult(verifier="task_verify_error", summary=js_err)
    checks["js_syntax_ok"] = js_ok
    if js_err:
        checks["js_error"] = js_err
    score_parts.append(1.0 if js_ok else 0.0)

    # Preserve literals for mini-notation and reject contract tokens hidden in comments.
    tokens = re.compile(r"""(["'`])(?:\\.|(?!\1).)*?\1|//[^\n]*|/\*.*?\*/""", re.S)
    source = tokens.sub(lambda m: m[0] if m[1] else " ", code)
    calls = tokens.sub(" ", code)
    call_names = set(re.findall(r"\b([a-zA-Z_$][\w$]*)\s*\(", calls))
    mini_ok, mini_errs = check_mini_notation_balance(source)
    checks["mini_notation_balanced"] = mini_ok
    if mini_errs:
        checks["mini_notation_errors"] = mini_errs
    score_parts.append(1.0 if mini_ok else 0.0)

    has_strudel_api = any(p[:-1] in call_names for p in STRUDEL_PRIMITIVES)
    checks["uses_strudel_primitives"] = has_strudel_api
    score_parts.append(1.0 if has_strudel_api else 0.0)

    if js_ok and has_strudel_api:
        rt_ok, rt_err, rt_events = check_strudel_runtime(code)
    else:
        rt_ok, rt_err, rt_events = False, js_err or "Skipped runtime eval due to JS/API failure", 0
    checks["strudel_runtime_ok"] = rt_ok
    checks["strudel_event_count"] = rt_events
    if rt_err:
        checks["strudel_runtime_error"] = rt_err
    score_parts.append(1.0 if rt_ok else 0.0)

    # Contract constraints (inspired by TuneLM GRPO reward contracts)
    contract_issues: list[str] = []

    if contract.get("forbid_drums"):
        drum_hits = DRUM_PATTERNS.findall(code)
        checks["no_drums_enforced"] = len(drum_hits) == 0
        if drum_hits:
            contract_issues.append(f"Forbidden drum/percussion tokens found: {sorted(set(drum_hits))}")
        score_parts.append(1.0 if not drum_hits else 0.0)

    def present(token: str) -> bool:
        if token.endswith("(") or token in {"setcpm", "setcps", "euclid"}:
            return token.rstrip("(") in call_names
        return token.lower() in source.lower()

    for req_token in contract.get("require_any", []):
        options = req_token if isinstance(req_token, list) else [req_token]
        ok = any(present(t) for t in options)
        if not ok:
            contract_issues.append(f"Missing any of required constructs: {options}")
        score_parts.append(float(ok))

    if contract.get("require_regex"):
        for pat in contract["require_regex"]:
            ok = bool(re.search(pat, source, re.IGNORECASE))
            if not ok:
                contract_issues.append(f"Regex constraint not matched: {pat}")
            score_parts.append(1.0 if ok else 0.0)

    if contract.get("forbid_regex"):
        for pat in contract["forbid_regex"]:
            ok = not bool(re.search(pat, source, re.IGNORECASE))
            if not ok:
                contract_issues.append(f"Forbidden pattern matched: {pat}")
            score_parts.append(1.0 if ok else 0.0)

    checks["contract_issues"] = contract_issues
    score = round(sum(score_parts) / max(len(score_parts), 1), 3)
    if not js_ok or not mini_ok or not has_strudel_api or not rt_ok or checks.get("no_drums_enforced") is False:
        score = 0.0
    passed = js_ok and mini_ok and has_strudel_api and rt_ok and len(contract_issues) == 0
    summary = (
        f"Strudel compiled and evaluated cleanly ({rt_events} events across 16 cycles) with all contract checks passed."
        if passed
        else "; ".join(
            [x for x in [js_err, rt_err, *mini_errs, *contract_issues] if x]
        )
        or "Strudel check failed"
    )
    return VerificationResult(
        verifier="strudel_check",
        passed=passed,
        score=score,
        summary=summary,
        details=checks,
    )
