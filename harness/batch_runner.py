"""Hybrid candidate scheduling and result collection."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable

from pydantic import TypeAdapter

from harness.batch_judges import run_batch_judge
from harness.batch_state import manifest_for, signature, use_batch
from harness.batch_transport import _run_openai_batch, _run_openrouter_batch
from harness.evaluators.deterministic import run_deterministic_verifier
from harness.evaluators.scoring import compute_final_score as _compute_final_score
from harness.extractor import build_strudel_url, extract_artifact, save_artifact
from harness.metrics import capture
from harness.models_schema import (
    Identifier,
    ModelConfig,
    ModelResponse,
    TaskDefinition,
    TaskRunResult,
    TurnTrace,
    VerificationResult,
)
from harness.providers import build_provider
from harness.registry import RUNS_DIR
from harness.runner import execute_single_task
from harness.tasks import incompatibility, prepare_task


async def _finalize_single_turn_result(
    model_cfg: ModelConfig,
    task: TaskDefinition,
    output_dir: Path,
    prompt_text: str,
    prompt_context: dict[str, Any],
    copied_inputs: list[str],
    resp: ModelResponse,
    *,
    enable_browser: bool = True,
) -> TaskRunResult:
    """Run extraction, deterministic verification, and Playwright rendering on a single-turn ModelResponse."""
    final_content = resp.content or ""
    last_finish_reason = resp.finish_reason or "stop"
    if last_finish_reason.lower() in {"length", "max_tokens", "max_output_tokens"}:
        last_finish_reason = "length"

    turns = [
        TurnTrace(
            turn=1,
            role="assistant",
            content=f"[ERROR] {resp.error}" if resp.error else final_content,
            reasoning=resp.reasoning,
            tool_calls=resp.tool_calls,
            latency_seconds=resp.latency_seconds,
        )
    ]
    extracted, ext = extract_artifact(final_content, task.artifact_type) if not resp.error else ("", "")
    artifact_path = save_artifact(extracted, ext, output_dir, task.artifact_type) if extracted else None
    strudel_url = build_strudel_url(extracted) if (task.artifact_type == "strudel" and extracted) else None

    incomplete = last_finish_reason == "length" or (
        not extracted.strip() and task.artifact_type != "tool_calls"
    )
    error_msg = resp.error
    verification = None
    if not error_msg and incomplete:
        verification = VerificationResult(
            verifier="completion",
            passed=False if "auto" in task.eval_modes else None,
            score=0.0,
            summary="Response truncated, empty or missing a final turn",
        )
    elif not error_msg:
        verification = await asyncio.to_thread(
            run_deterministic_verifier, task, final_content, extracted, turns, prompt_context
        )
        if verification and verification.verifier == "task_verify_error":
            error_msg = verification.summary

    browser_render = None
    if (
        enable_browser
        and not incomplete
        and error_msg is None
        and task.artifact_type in ("html", "svg", "p5js", "glsl")
        and artifact_path is not None
    ):
        from harness.evaluators.browser_render import render_artifact_in_browser

        target_html = output_dir / "preview.html" if task.artifact_type == "svg" else artifact_path
        browser_render = await render_artifact_in_browser(
            target_html,
            output_dir,
            capture_frame2=(task.suite in ("gamedev", "creative_image") and task.artifact_type != "svg"),
            capture_mobile=(task.suite == "webdev"),
            probes=task.expected.get("browser"),
            viewport=(960, 600)
            if task.input_images
            else (1440, 900)
            if task.suite == "webdev"
            else (1280, 800),
        )

    res = TaskRunResult(
        task_id=task.id,
        score_policy=task.score_policy,
        task_title=task.title,
        suite=task.suite,
        difficulty=task.difficulty,
        artifact_type=task.artifact_type,
        model_name=model_cfg.name,
        model_id=model_cfg.batch_model or model_cfg.model,
        status="error" if error_msg else "completed",
        finish_reason=last_finish_reason,
        truncated=(last_finish_reason == "length"),
        error=error_msg,
        prompt_used=prompt_text,
        input_images=copied_inputs,
        raw_content=final_content,
        reasoning=resp.reasoning,
        extracted_artifact=extracted,
        artifact_file=artifact_path.name if artifact_path else None,
        strudel_embed_url=strudel_url,
        turns=turns,
        usage=resp.usage,
        latency_seconds=round(resp.latency_seconds, 3),
        ttft_seconds=resp.ttft_seconds,
        tokens_per_second=resp.tokens_per_second,
        verification=verification,
        browser_render=browser_render,
        judge=None,
    )
    capture(res, model_cfg.profile, batch=True)
    res.final_score = _compute_final_score(res)
    (output_dir / "result.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
    return res


async def run_hybrid_batch_suite(
    models: list[ModelConfig],
    tasks: list[TaskDefinition],
    *,
    run_id: str,
    judge_cfg: ModelConfig | None = None,
    judge_mode: str = "subjective",
    enable_browser: bool = True,
    sync_concurrency: int = 4,
    batch_size: int = 32,
    sync_fallback: bool = False,
    runs_dir: Path = RUNS_DIR,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> Path:
    """Run all models via Batch API (for eligible single-turn tasks) + async sync (for multi-turn & non-batch models), then Gemini Batch Judge."""
    if any(t.split != "public" for t in tasks):
        raise ValueError("Private tasks cannot use batch providers")
    run_dir = runs_dir / TypeAdapter(Identifier).validate_python(run_id)
    if run_id in {"latest", "latest_merged"} or run_dir.is_symlink() or sync_concurrency < 1:
        raise ValueError("Invalid run path or sync concurrency")
    if judge_cfg and judge_cfg.batch_api not in {"gemini", "openrouter"}:
        raise ValueError("Use judge for non-batch models or panels")
    task_map = {t.id: t for t in tasks}
    manifest = manifest_for(run_dir, models, tasks, seed, batch_size, judge_cfg)
    jobs_dir = run_dir / "_batch_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    tmp = run_dir / "manifest.json.tmp"
    tmp.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(run_dir / "manifest.json")

    def _is_done(m_name: str, tid: str) -> bool:
        rf = run_dir / m_name / tid / "result.json"
        if not rf.is_file():
            return False
        try:
            d = json.loads(rf.read_text(encoding="utf-8"))
            return d.get("status") == "completed"
        except Exception:
            return False

    async def _run_model(cfg: ModelConfig) -> None:
        eligible = []
        for t in tasks:
            if reason := incompatibility(cfg, t):
                log(f"[{cfg.name}] Skipping {t.id}: {reason}")
            else:
                eligible.append(t)
        # Partition BEFORE skipping completed items so a restart cannot shift chunk boundaries.
        singles = [t for t in eligible if use_batch(cfg, t)]
        sync_queue = [t for t in eligible if not use_batch(cfg, t) and not _is_done(cfg.name, t.id)]
        transport = _run_openai_batch if cfg.batch_api == "openai" else _run_openrouter_batch
        for start in range(0, len(singles), batch_size):
            chunk = singles[start : start + batch_size]
            pending = [t for t in chunk if not _is_done(cfg.name, t.id)]
            if not pending:
                continue
            key = signature([t.id for t in chunk])
            job_file = jobs_dir / f"{cfg.name}_{cfg.batch_api}_{key}.json"
            prepared = {}
            for t in pending:
                od = run_dir / cfg.name / t.id
                _, pt, ctx, msgs, images = prepare_task(t, od, seed)
                prepared[t.id] = (t, od, pt, ctx, msgs, images)
            # An uncertain submission/poll failure must never trigger a second billable submission.
            responses = await transport(cfg, prepared, job_file, log)
            for tid, (t, od, pt, ctx, _, images) in prepared.items():
                response = responses.get(tid) or ModelResponse(error="Missing batch response")
                if response.error and sync_fallback:
                    log(f"[{cfg.name}] Retrying failed item {tid} synchronously")
                    sync_queue.append(
                        t.model_copy(update={"max_tokens": manifest.output_budgets[cfg.name][tid]})
                    )
                    continue
                result = await _finalize_single_turn_result(
                    cfg, t, od, pt, ctx, images, response, enable_browser=enable_browser
                )
                log(f"[{cfg.name}] {tid}: {result.status}, score={result.final_score}")
        if sync_queue:
            prov = build_provider(cfg)
            sem = asyncio.Semaphore(max(1, sync_concurrency))
            log(
                f"[{cfg.name}] Running {len(sync_queue)} task(s) via async sync (concurrency={sync_concurrency})..."
            )

            async def _one(t: TaskDefinition) -> None:
                async with sem:
                    od = run_dir / cfg.name / t.id
                    res = await execute_single_task(
                        provider=prov,
                        model_cfg=cfg,
                        task=t,
                        output_dir=od,
                        enable_browser=enable_browser,
                        judge_providers=None,  # Judge later in a single Gemini Batch!
                        judge_mode=judge_mode,
                        seed=seed,
                    )
                    sc = f"{res.final_score * 100:.0f}%" if res.final_score is not None else "pending-judge"
                    log(
                        f"  [SYNC DONE]  {cfg.name:18s} | {t.id:28s} | status={res.status} | "
                        f"score={sc} | {res.latency_seconds:.1f}s | tok={res.usage.completion_tokens}{' TRUNC' if res.truncated else ''}"
                    )

            try:
                async with asyncio.TaskGroup() as group:
                    for task in sync_queue:
                        group.create_task(_one(task))
            finally:
                await prov.aclose()

    # Run models sequentially so OpenRouter credit pre-holds for :batch never collide,
    # while still keeping concurrency=4 within each sync model!
    for m in models:
        await _run_model(m)

    # 3. Batch-judge ALL subjective/visual tasks across all models (Gemini Direct or OpenRouter Batch)!
    if judge_cfg:
        await run_batch_judge(
            run_dir,
            judge_cfg,
            task_map,
            judge_mode=judge_mode,
            only_unjudged=True,
            models_filter={m.name for m in models},
            log=log,
        )

    return run_dir
