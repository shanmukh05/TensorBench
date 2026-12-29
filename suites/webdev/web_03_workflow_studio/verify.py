"""Deterministic structural & invariant verifier for web_03_workflow_studio."""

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
            verifier="web_03_workflow_studio",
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
            _has_id(html, eid) for eid in ("pipeline-tab", "run-pipeline", "pipeline-status")
        ),
        "dag_svg_bezier_edges": (
            "<svg" in low
            and bool(re.search(r"<path|createElementNS\([^)]*svg", html, re.I))
            and bool(re.search(r"""[MC]\s*\$\{|[MC]\s*["']\s*\+|bezier|cubic""", js, re.I))
        ),
        "cycle_detection": (
            bool(re.search(r"(cycle|cyclic|hasCycle|detectCycle|wouldCycle)", js, re.I))
            and bool(re.search(r"(visited|inDegree|indegree|recStack|visiting|stack|queue)", js, re.I))
        ),
        "topological_execution": (
            bool(re.search(r"(topo|topological|inDegree|indegree|levels|layers)", js, re.I))
            and bool(re.search(r"(edges|links|connections)", js, re.I))
        ),
        "interactive_wiring_and_kanban_dnd": (
            bool(re.search(r"(port|connect|wire|wiring|fromNode|sourceId)", js, re.I))
            and bool(re.search(r"(draggable|dragstart|ondragstart|pointerdown)", html, re.I))
        ),
        "undo_redo_json_persistence": (
            bool(re.search(r"(undo|history)", js, re.I))
            and bool(re.search(r"redo", js, re.I))
            and "JSON.stringify" in js
            and "JSON.parse" in js
            and "localStorage" in js
        ),
        "theme_toggle": bool(re.search(r"(light|dark|theme)", html, re.I)),
    }

    weights = {
        "valid_html_shell": 0.10,
        "substantial_code": 0.08,
        "no_external_images": 0.10,
        "no_external_js": 0.08,
        "required_dom_ids": 0.12,
        "dag_svg_bezier_edges": 0.10,
        "cycle_detection": 0.12,
        "topological_execution": 0.12,
        "interactive_wiring_and_kanban_dnd": 0.08,
        "undo_redo_json_persistence": 0.07,
        "theme_toggle": 0.03,
    }
    score = round(sum(weights[k] for k, ok in checks.items() if ok), 3)
    critical = ("valid_html_shell", "no_external_images", "no_external_js", "required_dom_ids")
    passed = all(checks[k] for k in critical) and score >= 0.75
    failed = [k for k, ok in checks.items() if not ok]

    summary = (
        f"Score {score:.2f} | passed={passed} | "
        + (f"failed: {', '.join(failed)}" if failed else "all DAG, cycle detection, topological, and Kanban checks passed")
    )
    return VerificationResult(
        verifier="web_03_workflow_studio",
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
