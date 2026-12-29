"""FastAPI backend for the TensorBench Interactive Studio."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from harness.providers import build_provider
from harness.registry import (
    RUNS_DIR,
    SUITE_METADATA,
    discover_models,
    discover_tasks,
    resolve_model,
)
from harness.runner import judge_saved_task, execute_single_task

STATIC_DIR = Path(__file__).resolve().parent / "static"
VOTES_FILE = RUNS_DIR / "arena_votes.json"

app = FastAPI(title="TensorBench Interactive Studio", version="0.2.0")


class VoteRequest(BaseModel):
    task_id: str
    model_a: str
    model_b: str
    winner: str  # "a" | "b" | "tie"
    blind: bool = True
    notes: str = ""


class JudgeTriggerRequest(BaseModel):
    run_id: str
    model_name: str
    task_id: str
    judge_model: str  # supports comma-separated panel too


class LiveRunRequest(BaseModel):
    model_name: str
    task_id: str
    judge_model: str | None = None
    enable_browser: bool = True


def _list_runs() -> list[dict[str, Any]]:
    if not RUNS_DIR.exists():
        return []
    runs = []
    for child in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        mf = child / "manifest.json"
        if child.is_dir() and mf.exists():
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                data["result_count"] = len(list(child.glob("*/*/result.json")))
                runs.append(data)
            except Exception:
                continue
    return runs


def _attach_urls(run_id: str, data: dict[str, Any]) -> dict[str, Any]:
    model = data["model_name"]
    task_id = data["task_id"]
    prefix = f"/artifacts/{run_id}/{model}/{task_id}"
    data["run_id"] = run_id

    atype = data.get("artifact_type")
    afile = data.get("artifact_file")
    if afile and atype == "svg":
        data["preview_url"] = f"{prefix}/preview.html"
    elif afile and atype in ("html", "p5js", "glsl"):
        data["preview_url"] = f"{prefix}/{afile}"
    else:
        data["preview_url"] = None

    br = data.get("browser_render") or {}
    data["screenshot_url"] = f"{prefix}/{br['screenshot_path']}" if br.get("screenshot_path") else None
    data["frame2_url"] = f"{prefix}/{br['frame2_screenshot_path']}" if br.get("frame2_screenshot_path") else None
    data["mobile_url"] = f"{prefix}/{br['mobile_screenshot_path']}" if br.get("mobile_screenshot_path") else None
    data["input_image_urls"] = [f"{prefix}/{img}" for img in data.get("input_images", [])]
    return data


def _load_run_results(run_id: str) -> list[dict[str, Any]]:
    if not RUNS_DIR.exists():
        return []

    if run_id == "latest_merged":
        merged: dict[tuple[str, str], dict[str, Any]] = {}
        for child in sorted(RUNS_DIR.iterdir(), key=lambda p: p.stat().st_mtime_ns):
            if not (child.is_dir() and (child / "manifest.json").exists()):
                continue
            for rf in sorted(child.glob("*/*/result.json")):
                try:
                    data = json.loads(rf.read_text(encoding="utf-8"))
                    merged[(data["model_name"], data["task_id"])] = _attach_urls(child.name, data)
                except Exception:
                    continue
        return list(merged.values())

    run_dir = RUNS_DIR / run_id
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    results = []
    for rf in sorted(run_dir.glob("*/*/result.json")):
        try:
            data = json.loads(rf.read_text(encoding="utf-8"))
            results.append(_attach_urls(run_id, data))
        except Exception:
            continue
    return results


def _load_votes() -> list[dict[str, Any]]:
    if not VOTES_FILE.exists():
        return []
    try:
        return json.loads(VOTES_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _compute_elo(votes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ratings: dict[str, float] = {}
    stats: dict[str, dict[str, int]] = {}
    k = 24.0
    for v in votes:
        ma, mb, w = v["model_a"], v["model_b"], v["winner"]
        ratings.setdefault(ma, 1200.0)
        ratings.setdefault(mb, 1200.0)
        stats.setdefault(ma, {"wins": 0, "losses": 0, "ties": 0})
        stats.setdefault(mb, {"wins": 0, "losses": 0, "ties": 0})
        ea = 1.0 / (1.0 + math.pow(10.0, (ratings[mb] - ratings[ma]) / 400.0))
        eb = 1.0 - ea
        if w == "a":
            sa, sb = 1.0, 0.0
            stats[ma]["wins"] += 1
            stats[mb]["losses"] += 1
        elif w == "b":
            sa, sb = 0.0, 1.0
            stats[mb]["wins"] += 1
            stats[ma]["losses"] += 1
        else:
            sa, sb = 0.5, 0.5
            stats[ma]["ties"] += 1
            stats[mb]["ties"] += 1
        ratings[ma] += k * (sa - ea)
        ratings[mb] += k * (sb - eb)

    return [
        {"model": m, "elo": round(r, 1), **stats[m]}
        for m, r in sorted(ratings.items(), key=lambda x: x[1], reverse=True)
    ]


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/catalog", response_class=HTMLResponse)
async def catalog_docs() -> HTMLResponse:
    from scripts.generate_docs import render_html_catalog

    return HTMLResponse(render_html_catalog())


@app.get("/api/overview")
async def get_overview() -> dict[str, Any]:
    models = discover_models()
    tasks = discover_tasks()
    runs = _list_runs()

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
    return {"models": safe_models, "suites": SUITE_METADATA, "tasks": safe_tasks, "runs": runs}


@app.get("/api/runs/{run_id}")
async def get_run_results(run_id: str) -> dict[str, Any]:
    return {"run_id": run_id, "results": _load_run_results(run_id)}


@app.get("/artifacts/{run_id}/{model}/{task_id}/{filename}")
async def serve_artifact(run_id: str, model: str, task_id: str, filename: str) -> FileResponse:
    target = (RUNS_DIR / run_id / model / task_id / filename).resolve()
    if not target.is_relative_to(RUNS_DIR.resolve()) or not target.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found")
    headers = {"Content-Security-Policy": "sandbox allow-scripts allow-modals"} if target.suffix in {".html", ".svg"} else {}
    return FileResponse(target, headers=headers)


@app.get("/api/votes")
async def get_votes() -> dict[str, Any]:
    votes = _load_votes()
    return {"votes": votes, "elo": _compute_elo(votes)}


@app.post("/api/votes")
async def post_vote(req: VoteRequest) -> dict[str, Any]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    votes = _load_votes()
    votes.append({**req.model_dump(), "timestamp": datetime.now(timezone.utc).isoformat()})
    VOTES_FILE.write_text(json.dumps(votes, indent=2), encoding="utf-8")
    return {"ok": True, "votes_count": len(votes), "elo": _compute_elo(votes)}


@app.post("/api/judge")
async def trigger_judge(req: JudgeTriggerRequest) -> dict[str, Any]:
    rf = RUNS_DIR / req.run_id / req.model_name / req.task_id / "result.json"
    if not rf.exists():
        raise HTTPException(status_code=404, detail="Task result not found")

    all_models = discover_models()
    try:
        j_cfgs = [resolve_model(j.strip(), all_models) for j in req.judge_model.split(",") if j.strip()]
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    task_map = {t.id: t for t in discover_tasks()}
    task = task_map.get(req.task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task definition not found")

    j_providers = [(c.name, build_provider(c)) for c in j_cfgs]
    res = await judge_saved_task(rf, task, j_providers, only_unjudged=False)
    return _attach_urls(req.run_id, json.loads(res.model_dump_json()))


@app.post("/api/run-task")
async def run_single_live(req: LiveRunRequest) -> dict[str, Any]:
    all_models = discover_models()
    try:
        m_cfg = resolve_model(req.model_name, all_models)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    task_map = {t.id: t for t in discover_tasks()}
    task = task_map.get(req.task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Unknown task '{req.task_id}'")

    j_providers = None
    if req.judge_model:
        j_cfgs = [resolve_model(j.strip(), all_models) for j in req.judge_model.split(",") if j.strip()]
        j_providers = [(c.name, build_provider(c)) for c in j_cfgs]

    run_id = "studio_live"
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    mf = run_dir / "manifest.json"
    if not mf.exists():
        mf.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "models": [m_cfg.name],
                    "suites": [task.suite],
                    "task_ids": [task.id],
                    "notes": "Live runs triggered from Interactive Studio",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    out_dir = run_dir / m_cfg.name / task.id
    provider = build_provider(m_cfg)
    res = await execute_single_task(
        provider=provider,
        model_cfg=m_cfg,
        task=task,
        output_dir=out_dir,
        enable_browser=req.enable_browser,
        judge_providers=j_providers,
        judge_mode="all" if j_providers else "subjective",
    )
    return _attach_urls(run_id, json.loads(res.model_dump_json()))
