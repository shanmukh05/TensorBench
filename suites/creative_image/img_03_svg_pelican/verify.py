from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any

from harness.models_schema import VerificationResult

REQUIRED_LAYERS = [
    "layer-sky",
    "layer-boardwalk",
    "layer-bike-back",
    "layer-pelican",
    "layer-bike-front",
    "layer-foreground",
]

PRIMITIVES = {"path", "circle", "ellipse", "rect", "polygon", "polyline", "line", "use"}


def _local(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def _parse_translate(transform: str) -> tuple[float, float]:
    dx = dy = 0.0
    for m in re.finditer(r"translate\(\s*([+-]?\d*\.?\d+)(?:[\s,]+([+-]?\d*\.?\d+))?\s*\)", transform or ""):
        dx += float(m.group(1))
        dy += float(m.group(2) or 0.0)
    return dx, dy


def _collect_wheel_circles(el: ET.Element, tx: float = 0.0, ty: float = 0.0, out: list[tuple[float, float, float]] | None = None) -> list[tuple[float, float, float]]:
    if out is None:
        out = []
    dx, dy = _parse_translate(el.attrib.get("transform", ""))
    nx, ny = tx + dx, ty + dy
    t = _local(el.tag)
    try:
        if t == "circle":
            r = float(el.attrib.get("r", "0"))
            if r >= 35.0:
                cx = float(el.attrib.get("cx", "0")) + nx
                cy = float(el.attrib.get("cy", "0")) + ny
                out.append((cx, cy, r))
        elif t == "ellipse":
            rx = float(el.attrib.get("rx", "0"))
            ry = float(el.attrib.get("ry", "0"))
            if rx >= 35.0 and ry >= 35.0 and abs(rx - ry) <= 10.0:
                cx = float(el.attrib.get("cx", "0")) + nx
                cy = float(el.attrib.get("cy", "0")) + ny
                out.append((cx, cy, (rx + ry) / 2.0))
    except ValueError:
        pass
    for child in el:
        _collect_wheel_circles(child, nx, ny, out)
    return out


def verify(artifact: str = "", **_: Any) -> VerificationResult:
    svg = (artifact or "").strip()
    if not svg:
        return VerificationResult(verifier="svg_pelican_check", passed=False, score=0.0, summary="Empty SVG")

    if "<!ENTITY" in svg or re.search(r"<script\b", svg, re.I) or re.search(r"<image\b", svg, re.I):
        return VerificationResult(
            verifier="svg_pelican_check",
            passed=False,
            score=0.0,
            summary="Disallowed SVG construct (<script>, <image>, or <!ENTITY>) found",
        )

    try:
        root = ET.fromstring(svg)
    except ET.ParseError as exc:
        return VerificationResult(verifier="svg_pelican_check", passed=False, score=0.0, summary=f"Malformed SVG XML: {exc}")

    if _local(root.tag) != "svg":
        return VerificationResult(verifier="svg_pelican_check", passed=False, score=0.0, summary="Root element is not <svg>")

    # ViewBox check
    vb = root.attrib.get("viewBox", "")
    vb_nums = re.findall(r"[+-]?\d*\.?\d+", vb)
    viewbox_ok = len(vb_nums) == 4 and float(vb_nums[2]) >= 600 and float(vb_nums[3]) >= 400

    # Document-order check for required layers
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
    primitives = sum(1 for el in all_els if _local(el.tag) in PRIMITIVES)
    curved_paths = sum(
        1
        for el in all_els
        if _local(el.tag) == "path" and bool(re.search(r"[CcQqSsTt]", el.attrib.get("d", "")))
    )

    # Spokes & bike detail check
    bike_els: list[ET.Element] = []
    for lid in ("layer-bike-back", "layer-bike-front"):
        if lid in id_elements:
            bike_els.extend(list(id_elements[lid].iter()))
    spokes_or_lines = sum(
        1
        for el in (bike_els or all_els)
        if _local(el.tag) == "line"
        or (_local(el.tag) == "path" and len(re.findall(r"\b[MLml]\s*[+-]?\d", el.attrib.get("d", ""))) >= 2)
    )
    pelican_prims = (
        sum(1 for el in id_elements["layer-pelican"].iter() if _local(el.tag) in PRIMITIVES)
        if "layer-pelican" in id_elements
        else 0
    )

    # Wheel ground alignment check (when circular wheels are detected)
    wheels = _collect_wheel_circles(root)
    # Cluster by cx (wheels should be >= 100 units apart) and pick largest outer tire radius per cluster
    clusters: list[tuple[float, float, float]] = []
    for cx, cy, r in sorted(wheels, key=lambda w: -w[2]):
        if all(abs(cx - ex) > 100.0 for ex, _, _ in clusters):
            clusters.append((cx, cy, r))
    if len(clusters) >= 2:
        w1, w2 = clusters[0], clusters[1]
        bottom_diff = abs((w1[1] + w1[2]) - (w2[1] + w2[2]))
        wheels_aligned = bottom_diff <= 18.0
    else:
        # Fallback if wheels drawn via arc paths
        arc_paths = sum(
            1 for el in (bike_els or all_els)
            if _local(el.tag) == "path" and bool(re.search(r"[Aa]", el.attrib.get("d", "")))
        )
        bottom_diff = None
        wheels_aligned = arc_paths >= 2

    checks = {
        "valid_viewbox": viewbox_ok,
        "required_layers_present": layers_present,
        "layers_back_to_front": layers_ordered,
        "rich_gradients": gradients >= 4,
        "vector_density": primitives >= 55,
        "curved_bezier_paths": curved_paths >= 12,
        "spoked_bike_detail": spokes_or_lines >= 16,
        "pelican_layer_detail": pelican_prims >= 10,
        "wheels_ground_aligned": wheels_aligned,
    }

    passed_count = sum(1 for v in checks.values() if v)
    total = len(checks)
    score = round(passed_count / total, 3)
    passed = all(checks.values())
    failed = [k for k, v in checks.items() if not v]

    summary = (
        f"SVG pelican checks passed ({passed_count}/{total}, primitives={primitives}, curves={curved_paths}, gradients={gradients})"
        if passed
        else f"Failed {len(failed)}/{total}: {', '.join(failed)}"
    )
    return VerificationResult(
        verifier="svg_pelican_check",
        passed=passed,
        score=score,
        summary=summary,
        details={
            "checks": checks,
            "primitives": primitives,
            "curved_paths": curved_paths,
            "gradients": gradients,
            "pelican_primitives": pelican_prims,
            "wheel_bottom_diff": round(bottom_diff, 2) if bottom_diff is not None else None,
        },
    )
