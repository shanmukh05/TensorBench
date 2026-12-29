"""Deterministic structural & invariant verifier for web_02_retro_os."""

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
            verifier="web_02_retro_os",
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
        "substantial_code": len(html) >= 4500 and len(js) >= 2000,
        "no_external_images": len(bad_imgs) == 0,
        "no_external_js": len(bad_scripts) == 0,
        "required_dom_ids": all(
            _has_id(html, eid) for eid in ("start-menu-btn", "start-menu", "launch-terminal", "taskbar-windows")
        ),
        "shared_vfs": (
            "/documents" in js
            and "/pictures" in js
            and "localStorage" in js
            and bool(re.search(r"(/system|/home)", js))
        ),
        "terminal_shell_commands": (
            all(
                bool(re.search(rf"""['"`]{cmd}\b|\bcase\s+['"`]{cmd}['"`]|\b{cmd}\s*:""", js))
                for cmd in ("ls", "cat", "grep", "help", "clear")
            )
            and bool(re.search(r"['\"`]neofetch['\"`]|neofetch", js, re.I))
            and bool(re.search(r"['\"`](cd|pwd|mkdir|touch|rm)['\"`]", js))
        ),
        "window_manager_drag_resize_snap": (
            bool(re.search(r"(mousedown|pointerdown)", js))
            and bool(re.search(r"(mousemove|pointermove)", js))
            and bool(re.search(r"zIndex|z-index", js))
            and bool(re.search(r"(resize|resizing)", js, re.I))
            and bool(re.search(r"(snap|half|tile|innerWidth\s*/\s*2)", js, re.I))
        ),
        "paint_canvas_and_vfs_save": (
            "<canvas" in low
            and bool(re.search(r"getContext\s*\(\s*['\"]2d['\"]", js))
            and "toDataURL" in js
            and "/pictures" in js
        ),
        "notepad_and_calculator": (
            bool(re.search(r"notepad", html, re.I))
            and bool(re.search(r"calculator", html, re.I))
            and bool(re.search(r"<textarea", low))
        ),
    }

    weights = {
        "valid_html_shell": 0.10,
        "substantial_code": 0.08,
        "no_external_images": 0.10,
        "no_external_js": 0.08,
        "required_dom_ids": 0.12,
        "shared_vfs": 0.14,
        "terminal_shell_commands": 0.12,
        "window_manager_drag_resize_snap": 0.12,
        "paint_canvas_and_vfs_save": 0.08,
        "notepad_and_calculator": 0.06,
    }
    score = round(sum(weights[k] for k, ok in checks.items() if ok), 3)
    critical = ("valid_html_shell", "no_external_images", "no_external_js", "required_dom_ids")
    passed = all(checks[k] for k in critical) and score >= 0.75
    failed = [k for k, ok in checks.items() if not ok]

    summary = (
        f"Score {score:.2f} | passed={passed} | "
        + (f"failed: {', '.join(failed)}" if failed else "all VFS, shell, and window manager checks passed")
    )
    return VerificationResult(
        verifier="web_02_retro_os",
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
