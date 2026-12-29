from __future__ import annotations

import json
import re
import subprocess
from typing import Any

from harness.models_schema import VerificationResult


def _extract_inline_scripts(html: str) -> list[str]:
    scripts: list[str] = []
    for attrs, body in re.findall(r"<script([^>]*)>(.*?)</script>", html, re.I | re.S):
        if re.search(r"\bsrc\s*=", attrs, re.I):
            continue
        if body.strip():
            scripts.append(body)
    return scripts


def _check_js_syntax(js_code: str) -> tuple[bool, str]:
    helper = (
        "const vm = require('vm');\n"
        "let src = '';\n"
        "process.stdin.on('data', d => src += d);\n"
        "process.stdin.on('end', () => {\n"
        "  try {\n"
        "    new vm.Script(src, { filename: 'sketch.js' });\n"
        "    process.stdout.write(JSON.stringify({ ok: true }));\n"
        "  } catch (e) {\n"
        "    process.stdout.write(JSON.stringify({ ok: false, error: e.message }));\n"
        "  }\n"
        "});\n"
    )
    try:
        proc = subprocess.run(["node", "-e", helper], input=js_code, text=True, capture_output=True, timeout=10)
        if proc.stdout.strip():
            data = json.loads(proc.stdout.strip())
            return bool(data.get("ok")), str(data.get("error", ""))
        return False, proc.stderr.strip() or "Node returned no output"
    except Exception as exc:
        return False, str(exc)


def verify(artifact: str = "", **_: Any) -> VerificationResult:
    html = (artifact or "").strip()
    if len(html) < 200:
        return VerificationResult(
            verifier="p5_painting_check",
            passed=False,
            score=0.0,
            summary="Empty or trivially short HTML artifact",
        )

    low = html.lower()
    inline_scripts = _extract_inline_scripts(html)
    js = "\n;\n".join(inline_scripts)

    js_ok, js_err = _check_js_syntax(js) if js.strip() else (False, "No inline <script> block found")

    checks: dict[str, bool] = {
        "has_html_doc": "<html" in low or "<!doctype" in low,
        "loads_p5": bool(re.search(r"p5(?:\.min)?\.js", html, re.I)),
        "js_syntax_ok": js_ok,
        "has_p5_lifecycle": bool(re.search(r"\bfunction\s+setup\s*\(|\bp\.setup\s*=", js))
        and bool(re.search(r"\bfunction\s+draw\s*\(|\bp\.draw\s*=", js))
        and bool(re.search(r"\bcreateCanvas\s*\(", js)),
        "deterministic_seeding": bool(re.search(r"\brandomSeed\s*\(", js))
        and bool(re.search(r"\bnoiseSeed\s*\(", js)),
        "offscreen_painterly_buffer": bool(re.search(r"\bcreateGraphics\s*\(", js)),
        "mouse_parallax": bool(re.search(r"\bmouseX\b", js)) and bool(re.search(r"\bmouseY\b", js)),
        "required_dom_ids": all(
            bool(re.search(rf"""\bid\s*=\s*["']{dom_id}["']""", html))
            for dom_id in ("seed-label", "btn-reseed", "btn-lighting", "btn-weather")
        ),
        "lighting_modes": sum(
            1 for m in ("dusk", "midnight", "storm") if m in low
        ) >= 3,
        "weather_modes": sum(
            1 for m in ("drizzle", "downpour", "typhoon") if m in low
        ) >= 3,
        "keyboard_reseed": bool(re.search(r"\b(?:keyPressed|keydown|keyup)\b", js)),
    }

    passed_count = sum(1 for v in checks.values() if v)
    total = len(checks)
    score = round(passed_count / total, 3) if js_ok else 0.0
    passed = all(checks.values())

    failed = [k for k, v in checks.items() if not v]
    summary = (
        f"p5 painting structural checks passed ({passed_count}/{total})"
        if passed
        else f"Failed {len(failed)}/{total}: {', '.join(failed)}" + (f" ({js_err})" if js_err else "")
    )
    return VerificationResult(
        verifier="p5_painting_check",
        passed=passed,
        score=score,
        summary=summary,
        details={"checks": checks, "js_error": js_err, "chars": len(html)},
    )
