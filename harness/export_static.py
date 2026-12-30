"""Export a 100% self-contained static Interactive Studio bundle for sharing on GitHub Pages / Vercel / X."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from harness.models_schema import RunManifest
from harness.registry import RUNS_DIR, SUITE_METADATA, discover_models, discover_tasks

STATIC_HTML_SRC = Path(__file__).resolve().parent.parent / "viewer" / "static" / "index.html"


def public_runs(run_id: str, task_ids: set[str]) -> Iterator[tuple[Path, dict]]:
    """Only real directories with a matching, public manifest may enter the showcase."""
    if RUNS_DIR.is_symlink() or not RUNS_DIR.is_dir():
        return
    if run_id == "latest_merged":
        paths = sorted(RUNS_DIR.iterdir(), key=lambda p: p.lstat().st_mtime_ns)
    elif run_id and Path(run_id).name == run_id and run_id != "..":
        paths = [RUNS_DIR / run_id]
    else:
        return
    for path in paths:
        mf = path / "manifest.json"
        if path.is_symlink() or mf.is_symlink() or not mf.is_file():
            continue
        try:
            raw = json.loads(mf.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("split", "public") != "public":
                continue
            manifest = RunManifest.model_validate(raw)
            if (
                manifest.run_id != path.name
                or not manifest.task_ids
                or not set(manifest.task_ids) <= task_ids
            ):
                continue
            if not (manifest.challenge_pairs.keys() | set(manifest.challenge_pairs.values())) <= task_ids:
                continue
            if not manifest.task_fingerprints.keys() <= task_ids:
                continue
            if any(not budgets.keys() <= task_ids for budgets in manifest.output_budgets.values()):
                continue
            yield path, manifest.model_dump(mode="json")
        except (OSError, ValueError):
            continue


def public_result(folder: Path, manifest: dict) -> dict | None:
    """Bind each result to the exact public run, model and task on disk."""
    model, task = folder.parent.name, folder.name
    if model not in manifest["models"] or task not in manifest["task_ids"]:
        return None
    rf = folder / "result.json"
    if folder.parent.is_symlink() or folder.is_symlink() or rf.is_symlink() or not rf.is_file():
        return None
    try:
        data = json.loads(rf.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("split", "public") != "public":
        return None
    if data.get("model_name") != model or data.get("task_id") != task:
        return None
    return data


def public_results(path: Path, manifest: dict) -> Iterator[tuple[Path, dict]]:
    for folder in sorted(path.iterdir()):
        if folder.name not in manifest["models"] or folder.is_symlink() or not folder.is_dir():
            continue
        for task in sorted(folder.iterdir()):
            if data := public_result(task, manifest):
                yield task, data


def public_files(folder: Path, data: dict) -> Iterator[Path]:
    """Allow only referenced artifacts, never arbitrary neighboring files."""
    browser = data.get("browser_render") or {}
    names = {data.get("artifact_file"), *data.get("input_images", [])}
    names.update(
        browser.get(k) for k in ("screenshot_path", "frame2_screenshot_path", "mobile_screenshot_path")
    )
    if data.get("artifact_type") == "svg":
        names.add("preview.html")
    for file in folder.iterdir():
        if file.name in names and file.name.startswith(("artifact.", "preview.", "input_", "screenshot_")):
            if not file.is_symlink() and file.is_file():
                yield file


def public_votes(task_ids: set[str]) -> list[dict]:
    file = RUNS_DIR / "arena_votes.json"
    if RUNS_DIR.is_symlink() or file.is_symlink() or not file.is_file():
        return []
    votes = json.loads(file.read_text(encoding="utf-8"))
    return [v for v in votes if isinstance(v, dict) and v.get("task_id") in task_ids]


def _studio_html() -> str:
    from harness.holdout import read_board

    html = STATIC_HTML_SRC.read_text(encoding="utf-8")
    board = json.dumps(read_board()).replace("<", "\\u003c")
    return html.replace("</head>", f"<script>window.__TB_OFFICIAL__ = {board};</script>\n</head>", 1)


def export_static_studio(
    run_id: str,
    out_dir: Path,
    *,
    hf_repo: str | None = None,
    hf_revision: str = "main",
) -> Path:
    """Export a static Interactive Studio bundle (either self-contained or backed by a Hugging Face Dataset)."""
    if Path(run_id).name != run_id or run_id in ("", ".", ".."):
        raise ValueError("Invalid run ID")
    tasks = discover_tasks()
    task_ids = {t.id for t in tasks}
    runs = [] if hf_repo else list(public_runs(run_id, task_ids))
    if not hf_repo and run_id != "latest_merged" and not runs:
        raise FileNotFoundError("Public run not found")
    html = _studio_html()
    if out_dir.exists() and any(out_dir.iterdir()):
        if out_dir.is_symlink() or not (out_dir / ".tensorbench-export").is_file():
            raise ValueError("Choose a new or empty output folder. Existing files were left untouched.")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / ".tensorbench-export").touch()
    if hf_repo:
        hf_cfg = {"repo_id": hf_repo, "revision": hf_revision}
        payload_script = (
            "<script>window.__HF_CONFIG__ = "
            + json.dumps(hf_cfg).replace("<", "\\u003c")
            + ";</script>\n</head>"
        )
        html = html.replace("</head>", payload_script, 1)
        (out_dir / "index.html").write_text(html, encoding="utf-8")
        _write_catalog(out_dir)
        _write_vercel_config(out_dir)
        return out_dir

    artifacts_root = out_dir / "artifacts"
    artifacts_root.mkdir(parents=True, exist_ok=True)

    # Collect results (either specific run or latest_merged across all runs)
    results: list[dict[str, Any]] = []
    merged = {}
    for path, manifest in runs:
        for folder, data in public_results(path, manifest):
            merged[(data["model_name"], data["task_id"])] = (path.name, folder, data)

    for src_run_id, task_dir, data in merged.values():
        m_name = data["model_name"]
        t_id = data["task_id"]
        dest_dir = artifacts_root / src_run_id / m_name / t_id
        if not dest_dir.resolve().is_relative_to(artifacts_root.resolve()):
            raise ValueError("Invalid result path")
        dest_dir.mkdir(parents=True, exist_ok=True)
        for f in public_files(task_dir, data):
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
        data["screenshot_url"] = (
            f"{rel_prefix}/{br['screenshot_path']}" if br.get("screenshot_path") else None
        )
        data["frame2_url"] = (
            f"{rel_prefix}/{br['frame2_screenshot_path']}" if br.get("frame2_screenshot_path") else None
        )
        data["mobile_url"] = (
            f"{rel_prefix}/{br['mobile_screenshot_path']}" if br.get("mobile_screenshot_path") else None
        )
        data["input_image_urls"] = [f"{rel_prefix}/{img}" for img in data.get("input_images", [])]
        results.append(data)

    models = discover_models()
    safe_models = [
        {
            "name": cfg.name,
            "display_name": cfg.label,
            "provider": cfg.provider,
            "model": cfg.model,
            "aliases": cfg.aliases,
            "has_api_key": False,
            "capabilities": cfg.capabilities.model_dump(),
            "profile": cfg.profile.model_dump(exclude_none=True),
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

    votes = public_votes(task_ids)
    run_info: dict[str, Any] = {"run_id": run_id, "result_count": len(results)}
    if run_id != "latest_merged":
        run_info["challenge_pairs"] = runs[0][1]["challenge_pairs"]
    summaries = {}
    for _, manifest in runs:
        summaries.update(manifest["model_summaries"])
    if summaries:
        run_info["model_summaries"] = summaries
    static_bundle = {
        "static_mode": True,
        "run_id": run_id,
        "overview": {
            "models": safe_models,
            "suites": {t.suite: SUITE_METADATA[t.suite] for t in tasks},
            "tasks": safe_tasks,
            "runs": [run_info],
        },
        "results": results,
        "votes": {"votes": votes, "elo": []},
    }

    payload_script = (
        "<script>window.__STATIC_DATA__ = "
        + json.dumps(static_bundle).replace("<", "\\u003c")
        + ";</script>\n</head>"
    )
    html = html.replace("</head>", payload_script, 1)
    (out_dir / "index.html").write_text(html, encoding="utf-8")

    # Bundle Task Catalog HTML and Vercel config so deploying `dist_showcase/` works in 1 command
    _write_catalog(out_dir)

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


def _write_catalog(out_dir: Path) -> None:
    from scripts.generate_docs import render_html_catalog

    (out_dir / "catalog.html").write_text(render_html_catalog(), encoding="utf-8")
