"""Deterministic structural & invariant verifier for web_01_luxury_landing."""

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
            verifier="web_01_luxury_landing",
            passed=False,
            score=0.0,
            summary="Empty HTML artifact",
            details={"empty": True},
        )

    low = html.lower()
    js = _extract_scripts(html)
    bad_imgs, bad_scripts = _check_external_assets(html)

    checks: dict[str, bool] = {
        "valid_html_shell": ("<!doctype" in low or "<html" in low) and "<style" in low and "<script" in low,
        "substantial_code": len(html) >= 3000 and len(js) >= 800,
        "no_external_images": len(bad_imgs) == 0,
        "no_external_js": len(bad_scripts) == 0,
        "required_dom_ids": all(
            _has_id(html, eid) for eid in ("currency-eur", "vault-total", "open-spec-drawer", "spec-drawer")
        ),
        "escapement_canvas": (
            "<canvas" in low
            and bool(re.search(r"getContext\s*\(\s*['\"]2d['\"]", js))
            and "requestAnimationFrame" in js
            and bool(re.search(r"Math\.(sin|cos)", js))
            and bool(re.search(r"(vph|beat|hz|escapement|balance|pallet)", html, re.I))
        ),
        "bullion_calculator_math": (
            bool(re.search(r"31\.103", js))
            and all(cur in html for cur in ("CHF", "USD", "EUR", "GBP"))
            and bool(re.search(r"(purity|fineness|999\.9|995|916\.7|750)", html, re.I))
            and bool(re.search(r"(custody|bps|spread|storage)", html, re.I))
        ),
        "accessible_drawer": (
            bool(re.search(r'role\s*=\s*["\']dialog["\']|aria-modal\s*=\s*["\']true["\']', html, re.I))
            and bool(re.search(r"Escape", js))
            and bool(re.search(r"(ArrowLeft|ArrowRight|Tab|focus\()", js))
        ),
        "typography_and_responsive": (
            "tabular-nums" in low and "@media" in low
        ),
        "booking_validation": (
            bool(re.search(r"<form|submit", low))
            and bool(re.search(r"(consultation|allocation|booking|vault)", html, re.I))
        ),
    }

    weights = {
        "valid_html_shell": 0.12,
        "substantial_code": 0.08,
        "no_external_images": 0.12,
        "no_external_js": 0.08,
        "required_dom_ids": 0.14,
        "escapement_canvas": 0.16,
        "bullion_calculator_math": 0.14,
        "accessible_drawer": 0.10,
        "typography_and_responsive": 0.03,
        "booking_validation": 0.03,
    }
    score = round(sum(weights[k] for k, ok in checks.items() if ok), 3)
    critical = ("valid_html_shell", "no_external_images", "no_external_js", "required_dom_ids")
    passed = all(checks[k] for k in critical) and score >= 0.75
    failed = [k for k, ok in checks.items() if not ok]

    summary = (
        f"Score {score:.2f} | passed={passed} | "
        + (f"failed: {', '.join(failed)}" if failed else "all structural & algorithmic checks passed")
    )
    return VerificationResult(
        verifier="web_01_luxury_landing",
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
