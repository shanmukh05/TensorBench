"""Deterministic verifier loader: delegates to task `verify.py` or built-in format verifiers."""

from __future__ import annotations

import importlib.util
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.evaluators.strudel_check import verify_strudel
from harness.models_schema import TaskDefinition, TurnTrace, VerificationResult


def load_task_module(task: TaskDefinition) -> Any | None:
    """Dynamically load `suites/<suite>/<task_id>/verify.py` if present."""
    if not task.task_dir:
        return None
    verify_path: Path = task.task_dir / "verify.py"
    if not verify_path.exists():
        return None
    spec = importlib.util.spec_from_file_location(f"task_verify_{task.id}", verify_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_deterministic_verifier(
    task: TaskDefinition,
    raw_content: str,
    extracted_artifact: str,
    turns: list[TurnTrace],
    prompt_context: dict[str, Any] | None = None,
) -> VerificationResult | None:
    """Run task-specific `verify.py` or a sensible built-in structural verifier."""
    if task.artifact_type == "json":
        try:
            data = parse_object(extracted_artifact)
        except (ValueError, RecursionError) as exc:
            return VerificationResult(verifier="json_parse", passed=False, score=0.0, summary=str(exc))
        if raw_content.strip() and raw_content.strip() != extracted_artifact.strip():
            fence = re.fullmatch(r"```(?:json)?\s*\n(.*)\n\s*```", raw_content.strip(), re.I | re.S)
            if not fence or fence[1].strip() != extracted_artifact.strip():
                return VerificationResult(verifier="json_format", passed=False, score=0.0,
                                          summary="Expected one JSON object without surrounding prose")
    mod = load_task_module(task)
    if mod is not None and hasattr(mod, "verify"):
        try:
            res = mod.verify(
                task=task,
                raw_content=raw_content,
                artifact=extracted_artifact,
                turns=turns,
                context=prompt_context or {},
            )
            if isinstance(res, VerificationResult):
                return res
            if isinstance(res, dict):
                return VerificationResult(**res)
        except Exception as exc:
            return VerificationResult(
                verifier="task_verify_error",
                summary=f"Verifier raised exception: {exc}",
            )

    # Built-in format fallbacks for creative/web/game tasks without custom verify.py
    if task.artifact_type == "strudel":
        return verify_strudel(extracted_artifact, contract=task.expected)

    if task.artifact_type == "svg":
        try:
            if "<!ENTITY" in extracted_artifact:
                raise ValueError("Entity declarations are unsupported")
            root = ET.fromstring(extracted_artifact)
            tags = [el.tag.split("}")[-1] for el in root.iter()]
            primitives = sum(t in {"path", "circle", "ellipse", "rect", "polygon", "polyline", "line", "use"} for t in tags)
            ok = tags[0] == "svg" and "viewBox" in root.attrib and primitives > 0
            summary = f"SVG structure valid={ok}, vector elements={primitives}"
        except (ValueError, ET.ParseError) as exc:
            ok, summary = False, f"Invalid SVG: {exc}"
        return VerificationResult(verifier="svg_structure", summary=summary, details={"structure_ok": ok})

    if task.artifact_type in ("html", "p5js", "glsl"):
        low = extracted_artifact.lower()
        has_html = "<html" in low or "<!doctype" in low
        has_script = "<script" in low
        return VerificationResult(
            verifier="html_structure",
            summary=f"HTML={has_html}, script={has_script}, size={len(extracted_artifact)} chars",
            details={"has_html": has_html, "has_script": has_script, "chars": len(extracted_artifact)},
        )

    if task.artifact_type == "json":
        expected = (prompt_context or {}).get("expected") or task.expected.get("answers")
        if expected:
            return grade_fields(task.id, data, expected)
        return VerificationResult(verifier="task_verify_error", summary="JSON task has no answer key")

    return None
