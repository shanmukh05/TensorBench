"""Publish TensorBench evaluation runs to a Hugging Face Dataset repository.

Dataset layout:
    <repo_id>/
    ├── README.md
    ├── index.json
    └── <ModelName>/
        └── <run_id>/
            ├── manifest.json
            ├── bundle.json
            └── <task_id>/
                ├── result.json
                ├── artifact.*
                ├── preview.html (for SVG)
                └── screenshot_*.png / input_*.png
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError

from harness.export_static import public_files, public_results, public_runs, public_votes
from harness.models_schema import TaskRunResult
from harness.registry import ROOT_DIR, SUITE_METADATA, discover_models, discover_tasks


def _load_hf_token() -> str:
    load_dotenv(ROOT_DIR / ".env.local", override=False)
    load_dotenv(ROOT_DIR / ".env", override=False)
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("Missing HF_TOKEN. Add HF_TOKEN=<token> to .env.local or your environment.")
    return token.strip()


def _safe_overview_payload(existing_models: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    models = discover_models()
    tasks = discover_tasks()
    by_name: dict[str, dict[str, Any]] = {
        m["name"]: m for m in (existing_models or []) if isinstance(m, dict) and m.get("name")
    }
    for cfg in models.values():
        by_name[cfg.name] = {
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
    return {
        "models": list(by_name.values()),
        "suites": {t.suite: SUITE_METADATA[t.suite] for t in tasks},
        "tasks": safe_tasks,
    }


def _build_dataset_card(repo_id: str, index_data: dict[str, Any]) -> str:
    runs = index_data.get("runs", [])
    rows = []
    for r in runs:
        sc = f"{r['mean_score'] * 100:.1f}%" if r.get("mean_score") is not None else "—"
        auto = f"{r['auto_pass']}/{r['auto_total']}" if r.get("auto_total") else "—"
        judge = f"{r['avg_judge']:.2f}/10" if r.get("avg_judge") is not None else "—"
        rows.append(
            f"| `{r['model_name']}` | `{r['run_id']}` | {r.get('result_count', 0)} | **{sc}** | {auto} | {judge} | {r.get('trunc_count', 0)} |"
        )
    table_md = "\n".join(rows) if rows else "| — | — | 0 | — | — | — | 0 |"
    return f"""---
pretty_name: TensorBench Evaluation Runs
license: mit
task_categories:
  - text-generation
tags:
  - benchmark
  - llm-evaluation
  - tensorbench
  - multimodal
---

# TensorBench Evaluation Runs

Public showcase runs, raw task traces, extracted artifacts, and Playwright screenshots published by [TensorBench](https://github.com/shanmukh05/TensorBench) and rendered live at [tensorwrites.com/tensorbench](https://tensorwrites.com/tensorbench).

## Directory Layout

```text
{repo_id}/
├── index.json                 # Master run catalog & task definitions
└── <ModelName>/
    └── <run_id>/
        ├── manifest.json      # Run configuration, budgets & model summary
        ├── bundle.json        # Pre-indexed results consumed by TensorBench Studio
        └── <task_id>/
            ├── result.json    # Complete raw trace, verifier & VLM judge output
            ├── artifact.*     # Extracted HTML / SVG / Python / JSON / Strudel
            └── screenshot_*.png
```

These examples are excluded from the official holdout leaderboard.

## Published Runs

| Model | Run ID | Tasks | Mean Score | Auto Pass | VLM Judge | Truncated |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
{table_md}
"""


def publish_run_to_hf(
    run_id: str,
    repo: str = "tensorbench",
    *,
    private: bool = False,
    models_filter: list[str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Upload `<ModelName>/<run_id>/...` for a run into a Hugging Face Dataset and update `index.json`."""
    task_ids = {task.id for task in discover_tasks()}
    if run_id == "latest_merged" or not (entry := next(public_runs(run_id, task_ids), None)):
        raise ValueError("Only individual public showcase runs may be published")
    run_dir, manifest_data = entry
    wanted = {m.lower() for m in models_filter or []}
    grouped: dict[str, list[tuple[Path, dict]]] = {}
    for folder, item in public_results(run_dir, manifest_data):
        name = folder.parent.name
        if not wanted or name.lower() in wanted:
            grouped.setdefault(name, []).append((folder, item))
    if not grouped:
        raise ValueError("No public model results found")

    token = _load_hf_token()
    api = HfApi(token=token)
    who = api.whoami()
    username = who["name"]
    repo_id = repo if "/" in repo else f"{username}/{repo}"

    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    # Fetch existing index.json if already present in the dataset repo
    existing_index: dict[str, Any] = {}
    try:
        cached = hf_hub_download(repo_id=repo_id, filename="index.json", repo_type="dataset", token=token)
        existing_index = json.loads(Path(cached).read_text(encoding="utf-8"))
    except (EntryNotFoundError, HfHubHTTPError, FileNotFoundError):
        existing_index = {}

    existing_runs: dict[tuple[str, str], dict[str, Any]] = {
        (r["model_name"], r["run_id"]): r
        for r in existing_index.get("runs", [])
        if isinstance(r, dict) and r.get("model_name") and r.get("run_id")
    }

    published_entries: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="tb_hf_stage_") as tmp:
        stage = Path(tmp)

        for model_name, items in grouped.items():
            rel_base = f"{model_name}/{run_id}"
            dest_run = stage / model_name / run_id
            dest_run.mkdir(parents=True, exist_ok=True)

            bundle_items: list[dict[str, Any]] = []
            for task_dir, data in items:
                task_id = task_dir.name
                dest_task = dest_run / task_id
                dest_task.mkdir(parents=True, exist_ok=True)

                for f in public_files(task_dir, data):
                    shutil.copy2(f, dest_task / f.name)
                (dest_task / "result.json").write_text(json.dumps(data), encoding="utf-8")
                data["run_id"] = run_id
                atype = data.get("artifact_type")
                afile = data.get("artifact_file")
                if afile and atype == "svg":
                    data["preview_url"] = f"./{task_id}/preview.html"
                elif afile and atype in ("html", "p5js", "glsl"):
                    data["preview_url"] = f"./{task_id}/{afile}"
                else:
                    data["preview_url"] = None

                br = data.get("browser_render") or {}
                data["screenshot_url"] = (
                    f"./{task_id}/{br['screenshot_path']}" if br.get("screenshot_path") else None
                )
                data["frame2_url"] = (
                    f"./{task_id}/{br['frame2_screenshot_path']}"
                    if br.get("frame2_screenshot_path")
                    else None
                )
                data["mobile_url"] = (
                    f"./{task_id}/{br['mobile_screenshot_path']}"
                    if br.get("mobile_screenshot_path")
                    else None
                )
                data["input_image_urls"] = [f"./{task_id}/{img}" for img in data.get("input_images", [])]
                bundle_items.append(data)

            # Write per-model/run manifest.json & bundle.json
            model_manifest = dict(manifest_data)
            model_manifest["model_name"] = model_name
            model_manifest["result_count"] = len(bundle_items)
            (dest_run / "manifest.json").write_text(json.dumps(model_manifest, indent=2), encoding="utf-8")
            (dest_run / "bundle.json").write_text(json.dumps(bundle_items), encoding="utf-8")

            scores = [r["final_score"] for r in bundle_items if r.get("final_score") is not None]
            attempts = [t for item in bundle_items for t in TaskRunResult.model_validate(item).attempts()]
            auto = [t["passed"] for t in attempts if t["passed"] is not None]
            auto_pass = sum(auto)
            judges = [t["judge_score"] for t in attempts if t.get("judge_score") is not None]
            trunc_count = sum(bool(t.get("truncated")) for t in attempts)

            model_summaries = {}
            all_ms = manifest_data.get("model_summaries") or {}
            if model_name in all_ms:
                model_summaries[model_name] = all_ms[model_name]

            entry = {
                "run_id": run_id,
                "model_name": model_name,
                "created_at": manifest_data.get("created_at") or datetime.now(timezone.utc).isoformat(),
                "published_at": datetime.now(timezone.utc).isoformat(),
                "result_count": len(bundle_items),
                "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
                "auto_pass": auto_pass,
                "auto_total": len(auto),
                "avg_judge": round(sum(judges) / len(judges), 2) if judges else None,
                "trunc_count": trunc_count,
                "base_path": rel_base,
                "bundle_path": f"{rel_base}/bundle.json",
                "manifest_path": f"{rel_base}/manifest.json",
                "challenge_pairs": manifest_data.get("challenge_pairs", {}),
                "model_summaries": model_summaries,
            }
            existing_runs[(model_name, run_id)] = entry
            published_entries.append(entry)

        ordered_runs = sorted(
            existing_runs.values(),
            key=lambda x: (x.get("created_at") or "", x.get("model_name") or ""),
            reverse=True,
        )

        votes = public_votes(task_ids)

        overview = _safe_overview_payload((existing_index.get("overview") or {}).get("models"))
        overview["runs"] = ordered_runs

        index_payload = {
            "schema_version": 1,
            "repo_id": repo_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "overview": overview,
            "runs": ordered_runs,
            "votes": {"votes": votes, "elo": []},
        }
        (stage / "index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
        (stage / "README.md").write_text(_build_dataset_card(repo_id, index_payload), encoding="utf-8")

        model_names_str = ", ".join(e["model_name"] for e in published_entries)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Publish {run_id} ({model_names_str})",
        )

    return repo_id, published_entries
