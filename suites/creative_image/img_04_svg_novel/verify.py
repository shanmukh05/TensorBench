from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any

from harness.models_schema import VerificationResult

REQUIRED_LAYERS = [
    "layer-ocean",
    "layer-conservatory-back",
    "layer-piano-body",
    "layer-keyboard-and-music",
    "layer-octopus",
    "layer-conservatory-front",
]

PRIMITIVES = {"path", "circle", "ellipse", "rect", "polygon", "polyline", "line", "use"}


def _local(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def verify(artifact: str = "", **_: Any) -> VerificationResult:
    svg = (artifact or "").strip()
    if not svg:
        return VerificationResult(verifier="svg_octopus_check", passed=False, score=0.0, summary="Empty SVG")

    if "<!ENTITY" in svg or re.search(r"<script\b", svg, re.I) or re.search(r"<image\b", svg, re.I):
        return VerificationResult(
            verifier="svg_octopus_check",
            passed=False,
            score=0.0,
            summary="Disallowed SVG construct (<script>, <image>, or <!ENTITY>) found",
        )

    try:
        root = ET.fromstring(svg)
    except ET.ParseError as exc:
        return VerificationResult(verifier="svg_octopus_check", passed=False, score=0.0, summary=f"Malformed SVG XML: {exc}")

    if _local(root.tag) != "svg":
        return VerificationResult(verifier="svg_octopus_check", passed=False, score=0.0, summary="Root element is not <svg>")

    vb = root.attrib.get("viewBox", "")
    vb_nums = re.findall(r"[+-]?\d*\.?\d+", vb)
    viewbox_ok = len(vb_nums) == 4 and float(vb_nums[2]) >= 800 and float(vb_nums[3]) >= 500

    all_els = list(root.iter())
    id_positions: dict[str, int] = {}
    id_elements: dict[str, ET.Element] = {}
    for idx, el in enumerate(all_els):
        el_id = el.attrib.get("id")
        if el_id and el_id not in id_positions:
            id_positions[el_id] = idx
            id_elements[el_id] = el

    layers_present = all(lid in id_positions for lid in REQUIRED_LAYERS)
    layers_ordered = layers_present and [id_positions[layer] for layer in REQUIRED_LAYERS] == sorted(
        id_positions[layer] for layer in REQUIRED_LAYERS
    )

    gradients = sum(1 for el in all_els if _local(el.tag) in {"linearGradient", "radialGradient"})
    clips_or_filters = sum(1 for el in all_els if _local(el.tag) in {"clipPath", "filter"})
    primitives = sum(1 for el in all_els if _local(el.tag) in PRIMITIVES)
    curved_paths = sum(
        1
        for el in all_els
        if _local(el.tag) == "path" and bool(re.search(r"[CcQqSsTt]", el.attrib.get("d", "")))
    )

    kb_prims = (
        sum(1 for el in id_elements["layer-keyboard-and-music"].iter() if _local(el.tag) in PRIMITIVES)
        if "layer-keyboard-and-music" in id_elements
        else 0
    )
    octo_prims = (
        sum(1 for el in id_elements["layer-octopus"].iter() if _local(el.tag) in PRIMITIVES)
        if "layer-octopus" in id_elements
        else 0
    )
    octo_curved = (
        sum(
            1
            for el in id_elements["layer-octopus"].iter()
            if _local(el.tag) == "path" and bool(re.search(r"[CcQqSsTt]", el.attrib.get("d", "")))
        )
        if "layer-octopus" in id_elements
        else 0
    )

    checks = {
        "valid_viewbox": viewbox_ok,
        "required_layers_present": layers_present,
        "layers_back_to_front": layers_ordered,
        "rich_gradients": gradients >= 5,
        "clip_or_filter_used": clips_or_filters >= 1,
        "vector_density": primitives >= 90,
        "curved_bezier_paths": curved_paths >= 20,
        "keyboard_and_sheet_detail": kb_prims >= 16,
        "octopus_tentacle_detail": octo_prims >= 22 and octo_curved >= 8,
    }

    passed_count = sum(1 for v in checks.values() if v)
    total = len(checks)
    score = round(passed_count / total, 3)
    passed = all(checks.values())
    failed = [k for k, v in checks.items() if not v]

    summary = (
        f"SVG octopus conservatory checks passed ({passed_count}/{total}, primitives={primitives}, octo_curves={octo_curved})"
        if passed
        else f"Failed {len(failed)}/{total}: {', '.join(failed)}"
    )
    return VerificationResult(
        verifier="svg_octopus_check",
        passed=passed,
        score=score,
        summary=summary,
        details={
            "checks": checks,
            "primitives": primitives,
            "curved_paths": curved_paths,
            "gradients": gradients,
            "clips_or_filters": clips_or_filters,
            "keyboard_primitives": kb_prims,
            "octopus_primitives": octo_prims,
            "octopus_curved_paths": octo_curved,
        },
    )
