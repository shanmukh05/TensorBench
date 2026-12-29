"""Deterministic structural & invariant verifier for game_04_arcade_playable."""

from __future__ import annotations

import re
from typing import Any

from harness.models_schema import TaskDefinition, TurnTrace, VerificationResult

ALLOWED_FONT_HOSTS = ("fonts.googleapis.com", "fonts.gstatic.com")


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


def _check_external_assets(html: str) -> tuple[list[str], list[str]]:
    bad_imgs = re.findall(r"""<img\b[^>]*\bsrc\s*=\s*["'](https?://[^"']+)["']""", html, re.I)
    for url in re.findall(r"""url\(\s*['"]?(https?://[^'")\s]+)['"]?\s*\)""", html, re.I):
        if not any(host in url.lower() for host in ALLOWED_FONT_HOSTS):
            bad_imgs.append(url)
    bad_scripts = re.findall(r"""<script\b[^>]*\bsrc\s*=\s*["'](https?://[^"']+)["']""", html, re.I)
    return bad_imgs, bad_scripts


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
            verifier="game_04_arcade_playable",
            passed=False,
            score=0.0,
            summary="Empty HTML artifact",
            details={"empty": True},
        )

    low = html.lower()
    js = _extract_scripts(html)
    bad_imgs, bad_scripts = _check_external_assets(html)

    checks: dict[str, bool] = {
        "valid_html_shell": ("<!doctype" in low or "<html" in low) and "<canvas" in low and "<script" in low,
        "substantial_code": len(html) >= 4500 and len(js) >= 2500,
        "no_external_images": len(bad_imgs) == 0,
        "no_external_js": len(bad_scripts) == 0,
        "required_dom_ids": all(_has_id(html, eid) for eid in ("start-btn", "game-state", "mute-toggle")),
        "fixed_timestep_accumulator": (
            "requestAnimationFrame" in js
            and bool(re.search(r"(accumulator|FIXED_DT|fixedDt|fixedStep|stepSize)", js, re.I))
            and bool(re.search(r"while\s*\([^)]*(accumulator|accum)", js, re.I))
        ),
        "exact_polygon_collision": (
            bool(re.search(r"(pointInPoly|polyIntersect|sat|separating|segmentsIntersect|segIntersect|cross\(|edge)", js, re.I))
            and bool(re.search(r"(vertices|verts|poly|hull)", js, re.I))
        ),
        "predictive_ufo_ai": (
            bool(re.search(r"(ufo|saucer)", js, re.I))
            and bool(re.search(r"(lead|intercept|predict|evade|avoid|steer)", js, re.I))
        ),
        "powerups_shield_triple_emp": (
            bool(re.search(r"shield", js, re.I))
            and bool(re.search(r"triple", js, re.I))
            and bool(re.search(r"\bemp\b|empWave|empPulse|empCharge", js, re.I))
        ),
        "procedural_webaudio_and_deterministic_rng": (
            bool(re.search(r"AudioContext|webkitAudioContext", js))
            and bool(re.search(r"createOscillator|createGain", js))
            and bool(re.search(r"(seed|mulberry|prng|xorshift|lcg)", js, re.I))
            and "localStorage" in js
        ),
    }

    weights = {
        "valid_html_shell": 0.08,
        "substantial_code": 0.07,
        "no_external_images": 0.08,
        "no_external_js": 0.08,
        "required_dom_ids": 0.10,
        "fixed_timestep_accumulator": 0.12,
        "exact_polygon_collision": 0.15,
        "predictive_ufo_ai": 0.12,
        "powerups_shield_triple_emp": 0.10,
        "procedural_webaudio_and_deterministic_rng": 0.10,
    }
    score = round(sum(weights[k] for k, ok in checks.items() if ok), 3)
    critical = ("valid_html_shell", "no_external_images", "no_external_js", "required_dom_ids")
    passed = all(checks[k] for k in critical) and score >= 0.75
    failed = [k for k, ok in checks.items() if not ok]

    summary = (
        f"Score {score:.2f} | passed={passed} | "
        + (f"failed: {', '.join(failed)}" if failed else "all fixed-timestep, polygon collision, predictive AI, powerup, and SFX checks passed")
    )
    return VerificationResult(
        verifier="game_04_arcade_playable",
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
