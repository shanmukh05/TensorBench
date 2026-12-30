"""FastAPI backend for the TensorBench Interactive Studio."""

from __future__ import annotations

import json
import math
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from harness.api import Evaluation, evaluate, plan
from harness.export_static import public_files, public_result, public_results, public_runs, public_votes
from harness.models_schema import Identifier
from harness.providers import build_provider
from harness.registry import (
    RUNS_DIR,
    SUITE_METADATA,
    discover_models,
    discover_tasks,
    resolve_model,
)
from harness.runner import judge_saved_task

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
    run_id: Identifier
    model_name: Identifier
    task_id: Identifier
    judge_model: str  # supports comma-separated panel too


class LiveRunRequest(BaseModel):
    model_name: str
    task_id: str
    judge_model: str | None = None
    enable_browser: bool = True


def _task_ids() -> set[str]:
    return {task.id for task in discover_tasks()}


def _list_runs(task_ids: set[str]) -> list[dict[str, Any]]:
    runs = []
    for path, data in public_runs("latest_merged", task_ids):
        data["result_count"] = sum(1 for _ in public_results(path, data))
        runs.append(data)
    return list(reversed(runs))


def _lookup(run_id: str, model: str, task_id: str) -> tuple[Path, dict]:
    if run_id != "latest_merged":
        for path, manifest in public_runs(run_id, _task_ids()):
            folder = path / model / task_id
            if data := public_result(folder, manifest):
                return folder, data
    raise HTTPException(status_code=404, detail="Task result not found")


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
    data["frame2_url"] = (
        f"{prefix}/{br['frame2_screenshot_path']}" if br.get("frame2_screenshot_path") else None
    )
    data["mobile_url"] = (
        f"{prefix}/{br['mobile_screenshot_path']}" if br.get("mobile_screenshot_path") else None
    )
    data["input_image_urls"] = [f"{prefix}/{img}" for img in data.get("input_images", [])]
    return data


def _load_run_results(run_id: str) -> list[dict[str, Any]]:
    runs = list(public_runs(run_id, _task_ids()))
    if not runs and run_id != "latest_merged":
        raise HTTPException(status_code=404, detail="Public run not found")
    merged = {}
    for path, manifest in runs:
        for _, data in public_results(path, manifest):
            merged[(data["model_name"], data["task_id"])] = _attach_urls(path.name, data)
    return list(merged.values())


def _load_votes() -> list[dict[str, Any]]:
    try:
        return public_votes(_task_ids())
    except (OSError, ValueError):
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


@app.get("/api/leaderboard")
async def get_leaderboard() -> dict[str, Any]:
    from harness.holdout import read_board

    return read_board()


@app.get("/api/overview")
async def get_overview() -> dict[str, Any]:
    models = discover_models()
    tasks = discover_tasks()
    runs = _list_runs({task.id for task in tasks})

    safe_models = [
        {
            "name": cfg.name,
            "display_name": cfg.label,
            "provider": cfg.provider,
            "model": cfg.model,
            "aliases": cfg.aliases,
            "has_api_key": bool(cfg.api_key),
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
    return {
        "models": safe_models,
        "suites": {t.suite: SUITE_METADATA[t.suite] for t in tasks},
        "tasks": safe_tasks,
        "runs": runs,
    }


@app.get("/api/runs/{run_id}")
async def get_run_results(run_id: Identifier) -> dict[str, Any]:
    return {"run_id": run_id, "results": _load_run_results(run_id)}


@app.get("/artifacts/{run_id}/{model}/{task_id}/{filename}")
def serve_artifact(run_id: Identifier, model: Identifier, task_id: Identifier, filename: str) -> FileResponse:
    folder, data = _lookup(run_id, model, task_id)
    target = folder / filename
    if target not in public_files(folder, data):
        raise HTTPException(status_code=404, detail="Artifact not found")
    headers = (
        {"Content-Security-Policy": "sandbox allow-scripts allow-modals"}
        if target.suffix in {".html", ".svg"}
        else {}
    )
    return FileResponse(target, headers=headers)


@app.get("/api/votes")
async def get_votes() -> dict[str, Any]:
    votes = _load_votes()
    return {"votes": votes, "elo": _compute_elo(votes)}


@app.post("/api/votes")
async def post_vote(req: VoteRequest) -> dict[str, Any]:
    if RUNS_DIR.is_symlink() or VOTES_FILE.is_symlink() or req.task_id not in _task_ids():
        raise HTTPException(status_code=422, detail="Public task required")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    votes = _load_votes()
    votes.append({**req.model_dump(), "timestamp": datetime.now(timezone.utc).isoformat()})
    VOTES_FILE.write_text(json.dumps(votes, indent=2), encoding="utf-8")
    return {"ok": True, "votes_count": len(votes), "elo": _compute_elo(votes)}


@app.post("/api/judge")
async def trigger_judge(req: JudgeTriggerRequest) -> dict[str, Any]:
    folder, data = _lookup(req.run_id, req.model_name, req.task_id)
    rf = folder / "result.json"
    if any(p.is_symlink() for p in folder.rglob("*")) or any(
        type(trial.get("trial")) is not int for trial in data.get("trials", [])
    ):
        raise HTTPException(status_code=422, detail="Unsafe trial files")

    all_models = discover_models()
    try:
        j_cfgs = [resolve_model(j.strip(), all_models) for j in req.judge_model.split(",") if j.strip()]
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    task_map = {t.id: t for t in discover_tasks()}
    task = task_map.get(req.task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task definition not found")

    if not j_cfgs or len({j.name for j in j_cfgs}) != len(j_cfgs):
        raise HTTPException(status_code=400, detail="Select a judge")
    j_providers = [(c.name, build_provider(c)) for c in j_cfgs]
    try:
        res = await judge_saved_task(rf, task, j_providers, only_unjudged=False)
    finally:
        for _, provider in j_providers:
            await provider.aclose()
    return _attach_urls(req.run_id, json.loads(res.model_dump_json()))


@app.post("/api/run-task")
async def run_single_live(req: LiveRunRequest) -> dict[str, Any]:
    if req.model_name.strip() == "all":
        raise HTTPException(status_code=422, detail="Choose one model")
    try:
        request = Evaluation(
            models=[req.model_name],
            tasks=[req.task_id],
            judges=req.judge_model.split(",") if req.judge_model else [],
            judge_mode="all",
            browser=req.enable_browser,
        )
        directory, results = await evaluate(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _attach_urls(directory.name, results[0].model_dump(mode="json"))


@app.middleware("http")
async def protect_writes(request: Request, call_next):
    from fastapi.responses import JSONResponse

    if request.method == "POST":
        origin = request.headers.get("origin")
        if request.url.path in {"/api/judge", "/api/run-task"} and not origin:
            token = os.environ.get("TENSORBENCH_API_TOKEN")
            header = request.headers.get("authorization", "")
            if not token or not secrets.compare_digest(header.encode(), f"Bearer {token}".encode()):
                return JSONResponse({"detail": "Use Studio or supply a bearer token"}, status_code=403)
        if origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "Cross-origin writes disabled"}, status_code=403)
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return JSONResponse({"detail": "Use application/json"}, status_code=415)
    return await call_next(request)


@app.post("/api/evaluations/plan")
def preview_evaluation(request: Evaluation) -> dict:
    try:
        return plan(request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/evaluations", status_code=201)
async def start_evaluation(request: Evaluation, authorization: str = Header(default="")) -> dict:
    """Run a named selection on this local Studio and return compact results."""
    token = os.environ.get("TENSORBENCH_API_TOKEN")
    if not token or not secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
        raise HTTPException(
            status_code=403, detail="Configure TENSORBENCH_API_TOKEN and supply a bearer token"
        )
    if request.models == ["all"] or not (request.tasks or request.suites or request.tags or request.paired):
        raise HTTPException(status_code=422, detail="Select explicit models and a task filter")
    try:
        directory, results = await evaluate(request)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail="Run already exists") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "run_id": directory.name,
        "results": [
            r.model_dump(
                include={
                    "task_id",
                    "model_name",
                    "status",
                    "final_score",
                    "truncated",
                    "pass_at_k",
                    "pass_all_k",
                    "trial_pass_rate",
                    "display_trial",
                }
            )
            for r in results
        ],
    }
