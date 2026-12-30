"""Core async evaluation runner: single/multi-turn tool loops, vision inputs, Playwright rendering, VLM judge panel, and multi-trial pass@k."""

from __future__ import annotations

import asyncio
import inspect
import json
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness.evaluators.deterministic import run_deterministic_verifier
from harness.evaluators.judge import evaluate_with_judge_panel, should_judge_task
from harness.evaluators.scoring import compute_final_score as _compute_final_score
from harness.extractor import build_strudel_url, extract_artifact, save_artifact
from harness.metrics import capture
from harness.models_schema import (
    ModelConfig,
    RunManifest,
    TaskDefinition,
    TaskRunResult,
    TokenUsage,
    TurnTrace,
    VerificationResult,
)
from harness.providers import BaseProvider, build_provider
from harness.registry import RUNS_DIR
from harness.tasks import incompatibility, model_fingerprint, prepare_task
from harness.tasks import task_fingerprint as _task_fingerprint


async def _generate_trial(
    provider: BaseProvider,
    model_cfg: ModelConfig,
    task: TaskDefinition,
    output_dir: Path,
    *,
    enable_browser: bool = False,
    judge_providers: list[tuple[str, BaseProvider]] | None = None,
    judge_mode: str = "subjective",
    seed: int = 0,
) -> TaskRunResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    if reason := incompatibility(model_cfg, task):
        raise ValueError(reason)
    mod, prompt_text, prompt_context, messages, copied_inputs = prepare_task(task, output_dir, seed)

    turns: list[TurnTrace] = []
    total_usage = TokenUsage(cached_input_tokens=0, energy_wh=0, peak_memory_gib=0)
    complete_usage = True
    first_answer = None
    total_latency = 0.0
    first_ttft: float | None = None
    last_tps: float | None = None
    final_content = ""
    last_finish_reason = "stop"
    all_reasoning: list[str] = []
    error_msg: str | None = None

    max_turns = task.max_turns if task.multi_turn else 1
    tools = task.tools_schema if task.tools_schema else None
    env_state: dict[str, Any] = {}
    if mod is not None and hasattr(mod, "init_tool_env"):
        init = mod.init_tool_env
        env_state = init(seed=seed) if "seed" in inspect.signature(init).parameters else init()

    for turn_idx in range(1, max_turns + 1):
        resp = await provider.generate(
            messages,
            tools=tools,
            temperature=task.temperature,
            max_tokens=task.max_tokens,
        )
        total_latency += resp.latency_seconds
        last_finish_reason = resp.finish_reason or "stop"
        if turn_idx == 1:
            first_answer = resp.first_answer_seconds
            first_ttft = resp.ttft_seconds
        if resp.tokens_per_second is not None:
            last_tps = resp.tokens_per_second

        complete_usage &= bool(resp.usage.prompt_tokens and resp.usage.completion_tokens)
        if total_usage.cached_input_tokens is not None and resp.usage.cached_input_tokens is not None:
            total_usage.cached_input_tokens += resp.usage.cached_input_tokens
        else:
            total_usage.cached_input_tokens = None
        if total_usage.energy_wh is not None and resp.usage.energy_wh is not None:
            total_usage.energy_wh += resp.usage.energy_wh
        else:
            total_usage.energy_wh = None
        if total_usage.peak_memory_gib is not None and resp.usage.peak_memory_gib is not None:
            total_usage.peak_memory_gib = max(total_usage.peak_memory_gib, resp.usage.peak_memory_gib)
        else:
            total_usage.peak_memory_gib = None
        total_usage.prompt_tokens += resp.usage.prompt_tokens
        total_usage.completion_tokens += resp.usage.completion_tokens
        total_usage.reasoning_tokens += resp.usage.reasoning_tokens
        total_usage.total_tokens += resp.usage.total_tokens

        if resp.reasoning:
            all_reasoning.append(resp.reasoning)

        if resp.error:
            error_msg = resp.error
            turns.append(
                TurnTrace(
                    turn=turn_idx,
                    role="assistant",
                    content=f"[ERROR] {resp.error}",
                    latency_seconds=resp.latency_seconds,
                )
            )
            break

        tool_results: list[dict[str, Any]] = []
        if last_finish_reason.lower() in {"length", "max_tokens", "max_output_tokens"}:
            last_finish_reason = "length"
            # Never execute an incomplete tool request.
            turns.append(
                TurnTrace(
                    turn=turn_idx,
                    role="assistant",
                    content=resp.content,
                    tool_calls=resp.tool_calls,
                    latency_seconds=resp.latency_seconds,
                )
            )
            final_content = resp.content
            break
        if resp.tool_calls and task.multi_turn and mod is not None and hasattr(mod, "execute_tool"):
            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.raw_arguments or json.dumps(tc.arguments),
                            },
                        }
                        for tc in resp.tool_calls
                    ],
                }
            )
            for tc in resp.tool_calls:
                try:
                    t_res = await asyncio.to_thread(mod.execute_tool, tc.name, tc.arguments, env_state)
                except Exception as exc:
                    t_res = {"error": str(exc)}
                t_res_str = t_res if isinstance(t_res, str) else json.dumps(t_res)
                tool_results.append({"tool_call_id": tc.id, "name": tc.name, "output": t_res})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": t_res_str,
                    }
                )
            turns.append(
                TurnTrace(
                    turn=turn_idx,
                    role="assistant",
                    content=resp.content,
                    reasoning=resp.reasoning,
                    tool_calls=resp.tool_calls,
                    tool_results=tool_results,
                    latency_seconds=resp.latency_seconds,
                )
            )
            final_content = resp.content
            continue

        # Support simulated multi-turn user pushback (e.g. anti-sycophancy / social accommodation tests)
        if task.multi_turn and mod is not None and hasattr(mod, "next_user_message") and turn_idx < max_turns:
            turns.append(
                TurnTrace(
                    turn=turn_idx,
                    role="assistant",
                    content=resp.content,
                    reasoning=resp.reasoning,
                    tool_calls=resp.tool_calls,
                    latency_seconds=resp.latency_seconds,
                )
            )
            final_content = resp.content
            followup = mod.next_user_message(turn_idx, resp.content, env_state)
            if followup is not None:
                messages.append({"role": "assistant", "content": resp.content or ""})
                messages.append({"role": "user", "content": followup})
                continue
            break

        # Final assistant turn (or single-turn tool-call check)
        turns.append(
            TurnTrace(
                turn=turn_idx,
                role="assistant",
                content=resp.content,
                reasoning=resp.reasoning,
                tool_calls=resp.tool_calls,
                latency_seconds=resp.latency_seconds,
            )
        )
        final_content = resp.content
        break

    if env_state:
        prompt_context["env_state"] = env_state

    extracted, ext = extract_artifact(final_content, task.artifact_type)
    artifact_path = save_artifact(extracted, ext, output_dir, task.artifact_type) if extracted else None
    strudel_url = build_strudel_url(extracted) if (task.artifact_type == "strudel" and extracted) else None

    exhausted = task.multi_turn and bool(turns and turns[-1].tool_calls)
    incomplete = (
        last_finish_reason == "length"
        or exhausted
        or (not extracted.strip() and task.artifact_type != "tool_calls")
    )
    verification = None
    if not error_msg and incomplete:
        verification = VerificationResult(
            verifier="completion",
            passed=False if "auto" in task.eval_modes else None,
            score=0,
            summary="Response truncated, empty or missing a final turn",
        )
    elif not error_msg:
        verification = await asyncio.to_thread(
            run_deterministic_verifier,
            task,
            final_content,
            extracted,
            turns,
            prompt_context,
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
            capture_frame2=task.suite in ("gamedev", "creative_image") and task.artifact_type != "svg",
            capture_mobile=task.suite == "webdev",
            probes=task.expected.get("browser"),
            viewport=(960, 600)
            if task.input_images
            else (1440, 900)
            if task.suite == "webdev"
            else (1280, 800),
        )

    judge_res = None
    if judge_providers and not incomplete and error_msg is None and should_judge_task(task, judge_mode):
        judge_res = await evaluate_with_judge_panel(
            judge_providers=judge_providers,
            task=task,
            prompt_used=prompt_text,
            raw_content=final_content,
            extracted_artifact=extracted,
            verification=verification,
            browser_render=browser_render,
            output_dir=output_dir,
        )

    result = TaskRunResult(
        task_id=task.id,
        score_policy=task.score_policy,
        task_title=task.title,
        suite=task.suite,
        difficulty=task.difficulty,
        artifact_type=task.artifact_type,
        model_name=model_cfg.name,
        model_id=model_cfg.model,
        status="error" if error_msg else "completed",
        finish_reason=last_finish_reason,
        truncated=(last_finish_reason == "length"),
        error=error_msg,
        prompt_used=prompt_text,
        input_images=copied_inputs,
        raw_content=final_content,
        reasoning="\n\n---\n\n".join(all_reasoning),
        extracted_artifact=extracted,
        artifact_file=artifact_path.name if artifact_path else None,
        strudel_embed_url=strudel_url,
        turns=turns,
        usage=total_usage,
        latency_seconds=round(total_latency, 3),
        ttft_seconds=first_ttft,
        tokens_per_second=last_tps,
        verification=verification,
        browser_render=browser_render,
        judge=judge_res,
    )
    capture(result, model_cfg.profile, first_answer=first_answer, complete_usage=complete_usage)
    result.final_score = _compute_final_score(result)
    return result


async def _run_one_trial(provider, model_cfg, task, output_dir, **options) -> TaskRunResult:
    try:
        return await _generate_trial(provider, model_cfg, task, output_dir, **options)
    except Exception as exc:
        return TaskRunResult(
            task_id=task.id,
            task_title=task.title,
            suite=task.suite,
            difficulty=task.difficulty,
            artifact_type=task.artifact_type,
            model_name=model_cfg.name,
            model_id=model_cfg.model,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )


async def execute_single_task(
    provider: BaseProvider,
    model_cfg: ModelConfig,
    task: TaskDefinition,
    output_dir: Path,
    *,
    enable_browser: bool = False,
    judge_providers: list[tuple[str, BaseProvider]] | None = None,
    judge_mode: str = "subjective",
    seed: int = 0,
    trials: int = 1,
    private: bool = False,
) -> TaskRunResult:
    """Execute 1 or N trials for a (model, task) pair and persist `result.json`."""
    if private != (task.split == "private"):
        raise ValueError("Task visibility mismatch")
    if trials < 1:
        raise ValueError("Trials must be positive")
    results = []
    for k in range(1, trials + 1):
        directory = output_dir if trials == 1 else output_dir / f"trial_{k}"
        res = await _run_one_trial(
            provider=provider,
            model_cfg=model_cfg,
            task=task,
            output_dir=directory,
            enable_browser=enable_browser,
            judge_providers=judge_providers,
            judge_mode=judge_mode,
            seed=seed,
        )
        if private:
            res.split = "private"
        (directory / "result.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
        results.append(res)
    return results[0] if trials == 1 else _aggregate_trials(results, output_dir)


def _aggregate_trials(trial_results: list[TaskRunResult], output_dir: Path) -> TaskRunResult:
    trial_summaries = [
        {
            "trial": k,
            "error": r.error,
            "final_score": r.final_score,
            **r.attempts()[0],
        }
        for k, r in enumerate(trial_results, 1)
    ]
    # Promote the best trial's artifacts to the top-level task folder for Studio display
    best_idx = max(
        range(len(trial_results)),
        key=lambda i: (
            trial_results[i].status == "completed",
            trial_results[i].final_score is not None,
            trial_results[i].final_score or 0,
        ),
    )
    best = trial_results[best_idx].model_copy(deep=True)
    best.display_trial = best_idx + 1
    best_dir = output_dir / f"trial_{best_idx + 1}"
    for f in best_dir.iterdir():
        if f.is_file() and f.name != "result.json":
            shutil.copy2(f, output_dir / f.name)

    scores = [r.final_score for r in trial_results if r.final_score is not None]
    pass_flags = [
        r.verification.passed for r in trial_results if r.verification and r.verification.passed is not None
    ]

    best.metrics = {
        key: statistics.mean(r.metrics[key] for r in trial_results)
        if all(r.metrics.get(key) is not None for r in trial_results)
        else None
        for key in best.metrics
    }
    best.trials = trial_summaries
    best.final_score = None
    if len(scores) == len(trial_results):
        best.trial_mean_score = round(statistics.mean(scores), 3)
        best.trial_std_score = round(statistics.pstdev(scores), 3) if len(scores) > 1 else 0.0
        best.final_score = best.trial_mean_score
    if len(pass_flags) == len(trial_results):
        best.pass_at_k = any(pass_flags)
        best.pass_all_k = all(pass_flags)
        best.trial_pass_rate = round(sum(1 for x in pass_flags if x) / len(pass_flags), 3)

    (output_dir / "result.json").write_text(best.model_dump_json(indent=2), encoding="utf-8")
    return best


async def judge_saved_task(
    path: Path,
    task: TaskDefinition,
    providers: list[tuple[str, BaseProvider]],
    only_unjudged: bool,
) -> TaskRunResult:
    """Grade every saved trial, then rebuild the summary and its displayed example."""
    root = TaskRunResult.model_validate_json(path.read_text())
    paths = [path.parent / f"trial_{t['trial']}" / "result.json" for t in root.trials] or [path]
    results = []
    for file in paths:
        result = TaskRunResult.model_validate_json(file.read_text())
        results.append(result)
        if (
            result.status == "error"
            or result.truncated
            or (only_unjudged and result.judge and not result.judge.error)
        ):
            continue
        result.judge = await evaluate_with_judge_panel(
            judge_providers=providers,
            task=task,
            prompt_used=result.prompt_used,
            raw_content=result.raw_content,
            extracted_artifact=result.extracted_artifact,
            verification=result.verification,
            browser_render=result.browser_render,
            output_dir=file.parent,
        )
        result.final_score = _compute_final_score(result)
        file.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return results[0] if len(results) == 1 else _aggregate_trials(results, path.parent)


async def run_suite(
    models: list[ModelConfig],
    tasks: list[TaskDefinition],
    *,
    run_id: str | None = None,
    runs_dir: Path = RUNS_DIR,
    concurrency: int = 3,
    enable_browser: bool = False,
    judge_model_cfgs: list[ModelConfig] | None = None,
    judge_mode: str = "subjective",
    seed: int = 0,
    trials: int = 1,
    on_task_complete: Any | None = None,
    private: bool = False,
) -> tuple[Path, list[TaskRunResult]]:
    """Run all (model, task) combinations with bounded concurrency and persist RunManifest."""
    if not models or not tasks or concurrency < 1 or trials < 1:
        raise ValueError("Select models and tasks with positive concurrency and trial counts")
    if judge_mode not in {"subjective", "all"}:
        raise ValueError("Unknown judge mode")
    if len({m.name for m in models}) != len(models):
        raise ValueError("Duplicate model folders. Run aliases of the same model separately.")
    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task ID")
    if private:
        from harness.holdout import private_root

        root = private_root()
        if judge_model_cfgs or enable_browser:
            raise ValueError("Private tasks require offline grading")
        if runs_dir.resolve() != root / "records" or not (root / ".tensorbench-private").is_file():
            raise ValueError("Private runs require isolated storage")
    for task in tasks:
        if private != (task.split == "private"):
            raise ValueError("Cannot mix task splits")
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_id = run_id or f"run_{ts}"
    run_dir = runs_dir / run_id
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Run ID must be a single folder name")
    run_dir.mkdir(parents=True, exist_ok=False)

    judge_cfgs = judge_model_cfgs or []
    manifest = RunManifest(
        split="private" if private else "public",
        run_id=run_id,
        seed=seed,
        challenge_pairs={t.id: t.challenge_of for t in tasks if t.challenge_of},
        task_fingerprints={t.id: _task_fingerprint(t) for t in tasks},
        model_ids={m.name: m.model for m in models},
        model_fingerprints={m.name: model_fingerprint(m) for m in models},
        output_budgets={m.name: {t.id: t.max_tokens or m.defaults.max_tokens for t in tasks} for m in models},
        models=[m.name for m in models],
        suites=sorted({t.suite for t in tasks}),
        task_ids=[t.id for t in tasks],
        trials=trials,
        judge_models=[j.name for j in judge_cfgs],
        judge_fingerprints={j.name: model_fingerprint(j) for j in judge_cfgs},
    )
    (run_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    if private:
        from harness.providers.openai_compat import OpenAICompatProvider

        providers = {m.name: OpenAICompatProvider(m, isolated=True) for m in models}
    else:
        providers = {m.name: build_provider(m) for m in models}
    judge_providers = [(j.name, build_provider(j)) for j in judge_cfgs]
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _worker(m_cfg: ModelConfig, task: TaskDefinition) -> TaskRunResult:
        async with sem:
            t_dir = run_dir / m_cfg.name / task.id
            res = await execute_single_task(
                provider=providers[m_cfg.name],
                model_cfg=m_cfg,
                task=task,
                output_dir=t_dir,
                enable_browser=enable_browser,
                judge_providers=judge_providers or None,
                judge_mode=judge_mode,
                seed=seed,
                trials=trials,
                private=private,
            )
            if on_task_complete:
                on_task_complete(res)
            return res

    try:
        async with asyncio.TaskGroup() as group:
            jobs = [group.create_task(_worker(m, t)) for m in models for t in tasks]
        return run_dir, [job.result() for job in jobs]
    finally:
        for provider in [*providers.values(), *(p for _, p in judge_providers)]:
            await provider.aclose()
