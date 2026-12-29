"""Deterministic structural & invariant verifier for game_03_3d_flight_sim."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from harness.models_schema import TaskDefinition, TurnTrace, VerificationResult

ALLOWED_SCRIPT_HOSTS = {"cdnjs.cloudflare.com", "unpkg.com", "esm.sh"}
ALLOWED_FONT_HOSTS = {"fonts.googleapis.com", "fonts.gstatic.com"}


def _extract_scripts(html: str) -> str:
    scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html, re.I | re.S)
    code = "\n".join(scripts)
    code = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    code = re.sub(r"//[^\n]*", " ", code)
    return code


def _has_id(html: str, elem_id: str) -> bool:
    pat = (
        rf"""\bid\s*=\s*["']{re.escape(elem_id)}["']"""
        rf"""|\.id\s*=\s*["']{re.escape(elem_id)}["']"""
        rf"""|setAttribute\(\s*["']id["']\s*,\s*["']{re.escape(elem_id)}["']"""
    )
    return bool(re.search(pat, html))


def _check_external_assets(html: str) -> tuple[list[str], list[str], bool]:
    bad_imgs = re.findall(r"""<img\b[^>]*\bsrc\s*=\s*["'](https?://[^"']+)["']""", html, re.I)
    for url in re.findall(r"""url\(\s*['"]?(https?://[^'")\s]+)['"]?\s*\)""", html, re.I):
        host = (urlparse(url).hostname or "").lower()
        if host not in ALLOWED_FONT_HOSTS:
            bad_imgs.append(url)

    bad_scripts: list[str] = []
    has_three_cdn = False
    script_urls = re.findall(r"""<script\b[^>]*\bsrc\s*=\s*["'](https?://[^"']+)["']""", html, re.I)
    script_blocks = "\n".join(re.findall(r"<script\b[^>]*>(.*?)</script>", html, re.I | re.S))
    script_urls += re.findall(r"""\bfrom\s*['"](https?://[^'"]+)['"]""", script_blocks, re.I)
    script_urls += re.findall(r"""['"]three[^'"]*['"]\s*:\s*['"](https?://[^'"]+)['"]""", script_blocks, re.I)
    for url in script_urls:
        host = (urlparse(url).hostname or "").lower()
        if host not in ALLOWED_SCRIPT_HOSTS:
            bad_scripts.append(url)
        elif "three" in url.lower():
            has_three_cdn = True
    return bad_imgs, bad_scripts, has_three_cdn


def verify(
    task: TaskDefinition,
    raw_content: str,
    artifact: str,
    turns: list[TurnTrace],
    context: dict[str, Any],
) -> VerificationResult:
    html = artifact if isinstance(artifact, str) else ""
    if not html.strip():
        return VerificationResult(
            verifier="game_03_3d_flight_sim",
            passed=False,
            score=0.0,
            summary="Empty HTML artifact",
            details={"empty": True},
        )

    low = html.lower()
    js = _extract_scripts(html)
    bad_imgs, bad_scripts, has_three_cdn = _check_external_assets(html)

    checks: dict[str, bool] = {
        "valid_html_shell": ("<!doctype" in low or "<html" in low) and "<script" in low,
        "substantial_code": len(html) >= 5000 and len(js) >= 3000,
        "no_external_images": len(bad_imgs) == 0,
        "allowed_threejs_cdn": has_three_cdn and len(bad_scripts) == 0,
        "threejs_scene_setup": all(
            tok in js for tok in ("WebGLRenderer", "PerspectiveCamera", "Scene", "requestAnimationFrame")
        ),
        "required_dom_ids": all(_has_id(html, eid) for eid in ("camera-toggle", "camera-mode")),
        "aerodynamic_lift_drag_stall": (
            bool(re.search(r"(aoa|angleOfAttack|alpha)", js, re.I))
            and bool(re.search(r"lift", js, re.I))
            and bool(re.search(r"drag", js, re.I))
            and bool(re.search(r"thrust", js, re.I))
            and bool(re.search(r"stall", html, re.I))
        ),
        "dynamic_wind_gusts": (
            bool(re.search(r"(wind|gust|turbulence)", js, re.I))
            and bool(re.search(r"Math\.(sin|cos)", js))
        ),
        "procedural_canyon_bridges_rings": (
            bool(re.search(r"(canyon|terrain|height)", js, re.I))
            and bool(re.search(r"bridge", js, re.I))
            and bool(re.search(r"(TorusGeometry|ring|gate)", js, re.I))
        ),
        "pitch_ladder_cockpit_hud": (
            bool(re.search(r"(pitch|horizon|ladder)", html, re.I))
            and bool(re.search(r"cockpit", html, re.I))
            and bool(re.search(r"(airspeed|altitude)", html, re.I))
        ),
    }

    weights = {
        "valid_html_shell": 0.08,
        "substantial_code": 0.07,
        "no_external_images": 0.08,
        "allowed_threejs_cdn": 0.09,
        "threejs_scene_setup": 0.10,
        "required_dom_ids": 0.10,
        "aerodynamic_lift_drag_stall": 0.16,
        "dynamic_wind_gusts": 0.10,
        "procedural_canyon_bridges_rings": 0.12,
        "pitch_ladder_cockpit_hud": 0.10,
    }
    score = round(sum(weights[k] for k, ok in checks.items() if ok), 3)
    critical = (
        "valid_html_shell",
        "no_external_images",
        "allowed_threejs_cdn",
        "threejs_scene_setup",
        "required_dom_ids",
    )
    passed = all(checks[k] for k in critical) and score >= 0.75
    failed = [k for k, ok in checks.items() if not ok]

    summary = (
        f"Score {score:.2f} | passed={passed} | "
        + (f"failed: {', '.join(failed)}" if failed else "all Three.js, aerodynamics, wind, canyon/bridges, and HUD checks passed")
    )
    return VerificationResult(
        verifier="game_03_3d_flight_sim",
        passed=passed,
        score=score,
        summary=summary,
        details={
            "checks": checks,
            "failed": failed,
            "bad_external_images": bad_imgs[:5],
            "bad_external_scripts": bad_scripts[:5],
            "html_chars": len(html),
            "js_chars": len(js),
        },
    )
