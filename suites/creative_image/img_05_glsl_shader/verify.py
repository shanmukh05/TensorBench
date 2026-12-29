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
        if re.search(r"""type\s*=\s*["']x-shader/""", attrs, re.I):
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
        "    new vm.Script(src, { filename: 'shader_host.js' });\n"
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


def _extract_fragment_shader(html: str) -> tuple[str, bool]:
    """Return (fragment_shader_source, starts_cleanly_or_trimmed)."""
    # 1. Look for <script type="x-shader/x-fragment">
    for attrs, body in re.findall(r"<script([^>]*)>(.*?)</script>", html, re.I | re.S):
        if re.search(r"x-shader/x-fragment", attrs, re.I):
            trimmed_in_js = bool(re.search(r"\.trim\s*\(\s*\)", html))
            starts_ok = body.startswith("#version 300 es") or (trimmed_in_js and body.lstrip().startswith("#version 300 es"))
            return body, starts_ok

    # 2. Look for JS template literals containing #version 300 es that are NOT the vertex shader
    candidates: list[str] = []
    for m in re.finditer(r"`((?:\\.|[^`])*)`", html, re.S):
        body = m.group(1)
        if "#version 300 es" in body and "gl_Position" not in body:
            candidates.append(body)
    if candidates:
        frag = max(candidates, key=len)
        trimmed_in_js = bool(re.search(r"\.trim\s*\(\s*\)", html))
        starts_ok = frag.startswith("#version 300 es") or (trimmed_in_js and frag.lstrip().startswith("#version 300 es"))
        return frag, starts_ok

    # 3. Fallback: raw GLSL string inside double/single quotes (e.g. wrap_glsl_as_html JSON string)
    m = re.search(r"(#version 300 es.*)", html, re.S)
    if m:
        return m.group(1), True
    return "", False


def verify(artifact: str = "", **_: Any) -> VerificationResult:
    html = (artifact or "").strip()
    if len(html) < 250:
        return VerificationResult(
            verifier="glsl_raymarch_check",
            passed=False,
            score=0.0,
            summary="Empty or trivially short GLSL/HTML artifact",
        )

    low = html.lower()
    js = "\n;\n".join(_extract_inline_scripts(html))
    js_ok, js_err = _check_js_syntax(js) if js.strip() else (False, "No inline JS found")
    frag, version_first_line = _extract_fragment_shader(html)
    # Strip comments from fragment shader for reliable static checks
    frag_clean = re.sub(r"//[^\n]*|/\*.*?\*/", " ", frag, flags=re.S)

    has_deprecated_glsl1 = bool(
        re.search(r"\b(gl_FragColor|texture2D|varying|attribute)\b", frag_clean)
    )
    has_out_vec4 = bool(re.search(r"\bout\s+vec4\s+\w+\s*;", frag_clean))
    has_precision = bool(re.search(r"\bprecision\s+(?:highp|mediump)\s+float\s*;", frag_clean))

    # Ray marching loop check
    has_march_loop = bool(
        re.search(
            r"\bfor\s*\([^)]*<\s*(?:[4-9]\d|\d{3}|[A-Z_]*STEPS[A-Z_]*|MAX_ITERS?|ITERATIONS)",
            frag_clean,
            re.I,
        )
    )
    # Normal finite differences (multiple SDF samples or offset e.xyy / eps)
    has_normals = bool(
        re.search(r"\b(?:calcNormal|getNormal|estimateNormal|normal)\s*\(", frag_clean, re.I)
        or re.search(r"\bnormalize\s*\(\s*vec3\s*\(", frag_clean)
    )
    # Soft shadows
    has_shadows = bool(
        re.search(r"\b(?:softShadow|calcShadow|shadow)\s*\(", frag_clean, re.I)
    )
    # Optical shading: reflect + refract + Fresnel
    has_reflect = bool(re.search(r"\breflect\s*\(", frag_clean))
    has_refract = bool(re.search(r"\brefract\s*\(", frag_clean))
    has_fresnel = bool(
        re.search(r"\bfresnel\b", frag_clean, re.I)
        or re.search(r"pow\s*\(\s*(?:1\.0\s*-\s*(?:max|clamp)|clamp\s*\(\s*1\.0)", frag_clean)
    )
    # Tonemapping + gamma
    has_tonemap_gamma = bool(
        re.search(r"pow\s*\([^)]*(?:0\.4545|1\.0\s*/\s*2\.2)", frag_clean)
        or re.search(r"\b(?:aces|toneMap|tonemap)\b", frag_clean, re.I)
    )
    # Uniforms (supports comma-separated declarations like `uniform vec2 u_resolution, u_mouse;`)
    has_uniforms = (
        bool(re.search(r"\buniform\s+vec[23]\s+[^;]*\b(?:u_resolution|iResolution)\b", frag_clean))
        and bool(re.search(r"\buniform\s+float\s+[^;]*\b(?:u_time|iTime)\b", frag_clean))
        and bool(re.search(r"\buniform\s+vec[234]\s+[^;]*\b(?:u_mouse|iMouse)\b", frag_clean))
        and bool(re.search(r"\buniform\s+(?:int|float)\s+[^;]*\b(?:u_mode|u_theme|u_palette)\b", frag_clean))
    )

    checks = {
        "js_syntax_ok": js_ok,
        "uses_webgl2": bool(re.search(r"""getContext\s*\(\s*['"]webgl2['"]""", js)),
        "glsl300_version_first_line": bool(frag) and version_first_line,
        "glsl300_clean_syntax": has_out_vec4 and has_precision and not has_deprecated_glsl1,
        "required_uniforms": has_uniforms,
        "raymarch_loop": has_march_loop,
        "finite_diff_normals": has_normals,
        "soft_shadows": has_shadows,
        "refract_reflect_fresnel": has_reflect and has_refract and has_fresnel,
        "tonemap_and_gamma": has_tonemap_gamma,
        "compile_error_logging": "COMPILE_STATUS" in js and "console.error" in js,
        "hud_and_mode_controls": all(
            bool(re.search(rf"""\bid\s*=\s*["']{dom_id}["']""", html))
            for dom_id in ("status-pill", "btn-shader-mode")
        )
        and all(m in low for m in ("twilight aurora", "solar eclipse", "abyssal storm")),
    }

    passed_count = sum(1 for v in checks.values() if v)
    total = len(checks)
    hard_ok = js_ok and checks["uses_webgl2"] and checks["glsl300_version_first_line"] and checks["glsl300_clean_syntax"]
    score = round(passed_count / total, 3) if hard_ok else round(min(0.4, passed_count / total * 0.5), 3)
    if not js_ok or not frag:
        score = 0.0
    passed = all(checks.values())
    failed = [k for k, v in checks.items() if not v]

    summary = (
        f"GLSL ES 3.00 ray-march checks passed ({passed_count}/{total})"
        if passed
        else f"Failed {len(failed)}/{total}: {', '.join(failed)}" + (f" ({js_err})" if js_err else "")
    )
    return VerificationResult(
        verifier="glsl_raymarch_check",
        passed=passed,
        score=score,
        summary=summary,
        details={"checks": checks, "js_error": js_err, "frag_chars": len(frag)},
    )
