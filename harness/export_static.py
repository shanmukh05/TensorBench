"""Export a 100% self-contained static Interactive Studio bundle for sharing on GitHub Pages / Vercel / X."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from harness.registry import RUNS_DIR, SUITE_METADATA, discover_models, discover_tasks

STATIC_HTML_SRC = Path(__file__).resolve().parent.parent / "viewer" / "static" / "index.html"


def export_static_studio(
    run_id: str,
    out_dir: Path,
    *,
    hf_repo: str | None = None,
    hf_revision: str = "main",
) -> Path:
    """Export a static Interactive Studio bundle (either self-contained or backed by a Hugging Face Dataset)."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if hf_repo:
        html = STATIC_HTML_SRC.read_text(encoding="utf-8")
        hf_cfg = {"repo_id": hf_repo, "revision": hf_revision}
        payload_script = (
            "<script>window.__HF_CONFIG__ = "
            + json.dumps(hf_cfg).replace("<", "\\u003c")
            + ";</script>\n</head>"
        )
        html = html.replace("</head>", payload_script, 1)
        (out_dir / "index.html").write_text(html, encoding="utf-8")
        catalog_src = Path(__file__).resolve().parent.parent / "docs" / "testsuite_catalog.html"
        if catalog_src.exists():
            shutil.copy2(catalog_src, out_dir / "catalog.html")
        _write_vercel_config(out_dir)
        return out_dir

    artifacts_root = out_dir / "artifacts"
    artifacts_root.mkdir(parents=True, exist_ok=True)

    # Collect results (either specific run or latest_merged across all runs)
    results: list[dict[str, Any]] = []
    if run_id == "latest_merged":
        merged: dict[tuple[str, str], tuple[str, Path, dict[str, Any]]] = {}
        for child in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime_ns):
            if not (child.is_dir() and (child / "manifest.json").exists()):
                continue
            for rf in sorted(child.glob("*/*/result.json")):
                data = json.loads(rf.read_text(encoding="utf-8"))
                merged[(data["model_name"], data["task_id"])] = (child.name, rf.parent, data)
        items = list(merged.values())
    else:
        run_dir = RUNS_DIR / run_id
        if not run_dir.exists():
            raise FileNotFoundError(f"Run '{run_id}' not found under {RUNS_DIR}")
        items = []
        for rf in sorted(run_dir.glob("*/*/result.json")):
            data = json.loads(rf.read_text(encoding="utf-8"))
            items.append((run_id, rf.parent, data))

    for src_run_id, task_dir, data in items:
        m_name = data["model_name"]
        t_id = data["task_id"]
        dest_dir = artifacts_root / src_run_id / m_name / t_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        for f in task_dir.iterdir():
            if f.is_file() and f.name != "result.json":
                shutil.copy2(f, dest_dir / f.name)

        data["run_id"] = src_run_id
        rel_prefix = f"./artifacts/{src_run_id}/{m_name}/{t_id}"
        atype = data.get("artifact_type")
        afile = data.get("artifact_file")
        if afile and atype == "svg":
            data["preview_url"] = f"{rel_prefix}/preview.html"
        elif afile and atype in ("html", "p5js", "glsl"):
            data["preview_url"] = f"{rel_prefix}/{afile}"
        else:
            data["preview_url"] = None

        br = data.get("browser_render") or {}
        data["screenshot_url"] = f"{rel_prefix}/{br['screenshot_path']}" if br.get("screenshot_path") else None
        data["frame2_url"] = f"{rel_prefix}/{br['frame2_screenshot_path']}" if br.get("frame2_screenshot_path") else None
        data["mobile_url"] = f"{rel_prefix}/{br['mobile_screenshot_path']}" if br.get("mobile_screenshot_path") else None
        data["input_image_urls"] = [f"{rel_prefix}/{img}" for img in data.get("input_images", [])]
        results.append(data)

    models = discover_models()
    tasks = discover_tasks()
    safe_models = [
        {
            "name": cfg.name,
            "display_name": cfg.label,
            "provider": cfg.provider,
            "model": cfg.model,
            "aliases": cfg.aliases,
            "has_api_key": bool(cfg.api_key),
            "capabilities": cfg.capabilities.model_dump(),
            "notes": cfg.notes,
        }
        for cfg in models.values()
    ]
    safe_tasks = [
        {
            "id": t.id,
            "title": t.title,
            "suite": t.suite,
            "challenge_of": t.challenge_of,
            "difficulty": t.difficulty,
            "artifact_type": t.artifact_type,
            "eval_modes": t.eval_modes,
            "description": t.description,
            "inspiration": t.inspiration,
            "prompt": t.prompt,
            "rubric": t.rubric,
            "tags": t.tags,
            "multi_turn": t.multi_turn,
        }
        for t in tasks
    ]

    votes_file = RUNS_DIR / "arena_votes.json"
    votes = json.loads(votes_file.read_text(encoding="utf-8")) if votes_file.exists() else []

    run_info: dict[str, Any] = {"run_id": run_id, "result_count": len(results)}
    manifest = RUNS_DIR / run_id / "manifest.json"
    if run_id != "latest_merged" and manifest.is_file():
        manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
        run_info["challenge_pairs"] = manifest_data.get("challenge_pairs", {})
        if manifest_data.get("model_summaries"):
            run_info["model_summaries"] = manifest_data["model_summaries"]
    elif run_id == "latest_merged":
        merged_summaries: dict[str, Any] = {}
        for child in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime_ns):
            mf = child / "manifest.json"
            if child.is_dir() and mf.is_file():
                ms = json.loads(mf.read_text(encoding="utf-8")).get("model_summaries") or {}
                merged_summaries.update(ms)
        if merged_summaries:
            run_info["model_summaries"] = merged_summaries
    static_bundle = {
        "static_mode": True,
        "run_id": run_id,
        "overview": {
            "models": safe_models,
            "suites": SUITE_METADATA,
            "tasks": safe_tasks,
            "runs": [run_info],
        },
        "results": results,
        "votes": {"votes": votes, "elo": []},
    }

    html = STATIC_HTML_SRC.read_text(encoding="utf-8")
    payload_script = (
        "<script>window.__STATIC_DATA__ = "
        + json.dumps(static_bundle).replace("<", "\\u003c")
        + ";</script>\n</head>"
    )
    html = html.replace("</head>", payload_script, 1)
    (out_dir / "index.html").write_text(html, encoding="utf-8")

    # Bundle Task Catalog HTML and Vercel config so deploying `dist_showcase/` works in 1 command
    catalog_src = Path(__file__).resolve().parent.parent / "docs" / "testsuite_catalog.html"
    if catalog_src.exists():
        shutil.copy2(catalog_src, out_dir / "catalog.html")

    _write_vercel_config(out_dir)
    return out_dir


def _write_vercel_config(out_dir: Path) -> None:
    vercel_cfg = {
        "cleanUrls": False,
        "rewrites": [
            {"source": "/tensorbench", "destination": "/index.html"},
            {"source": "/tensorbench/", "destination": "/index.html"},
            {"source": "/tensorbench/catalog", "destination": "/catalog.html"},
            {"source": "/catalog", "destination": "/catalog.html"},
            {"source": "/tensorbench/:path*", "destination": "/:path*"},
        ],
        "headers": [
            {
                "source": "/artifacts/(.*)",
                "headers": [
                    {"key": "Cache-Control", "value": "public, max-age=31536000, immutable"},
                ],
            },
            {
                "source": "/tensorbench/artifacts/(.*)",
                "headers": [
                    {"key": "Cache-Control", "value": "public, max-age=31536000, immutable"},
                ],
            },
        ],
    }
    (out_dir / "vercel.json").write_text(json.dumps(vercel_cfg, indent=2), encoding="utf-8")
