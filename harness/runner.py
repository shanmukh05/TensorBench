"""Core async evaluation runner: single/multi-turn tool loops, vision inputs, Playwright rendering, VLM judge panel, and multi-trial pass@k."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness.evaluators.deterministic import load_task_module, run_deterministic_verifier
from harness.evaluators.judge import evaluate_with_judge_panel, should_judge_task
from harness.extractor import build_strudel_url, extract_artifact, save_artifact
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


def _compute_final_score(res: TaskRunResult) -> float | None:
    """Objective checks determine correctness. A successful render alone earns no credit."""
    if res.status == "error":
        return None
    if res.truncated or (not res.extracted_artifact.strip() and res.artifact_type != "tool_calls"):
        return 0.0
    if res.artifact_type in {"html", "svg", "p5js", "glsl"}:
        render = res.browser_render
        if not render or not render.rendered or not res.judge or res.judge.error or not res.judge.visually_judged:
            return None
        if render.non_blank is False:
            return 0.0
        score = res.judge.normalized_score
        if render.page_errors or render.console_errors or not all(render.interactions.values()):
            score = min(score, 0.5)
        return score
    if res.artifact_type == "strudel":
        if not res.verification or res.verification.score is None:
            return res.judge.normalized_score if (res.judge and not res.judge.error) else None
        if res.verification.score == 0.0:
            return 0.0
        if res.judge and not res.judge.error:
            return round(0.5 * res.verification.score + 0.5 * res.judge.normalized_score, 3)
        return res.verification.score
    if res.task_id == "wrt_02_speculative_world" and res.verification and res.verification.score is not None:
        if res.verification.score == 0.0:
            return 0.0
        if res.judge and not res.judge.error:
            return round(res.verification.score * res.judge.normalized_score, 3)
        return res.verification.score
    if res.verification and res.verification.score is not None:
        return res.verification.score
    if res.judge and not res.judge.error:
        return res.judge.normalized_score
    return None


def _task_fingerprint(task: TaskDefinition) -> str:
    # Inventory labels can change without affecting benchmark comparability.
    config = task.model_dump(exclude={"tags", "inspiration", "description", "title", "challenge_of"})
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    if task.task_dir:
        for name in ["verify.py", *task.input_images]:
            path = task.task_dir / name
            if path.is_file():
                digest.update(path.read_bytes())
    return digest.hexdigest()


def _build_initial_user_content(task: TaskDefinition, prompt_text: str, output_dir: Path) -> tuple[Any, list[str]]:
    """Build plain string or multimodal list if task includes `input_images`."""
    copied_names: list[str] = []
    if not task.input_images or not task.task_dir:
        return prompt_text, copied_names

    blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for rel in task.input_images:
        src = task.task_dir / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing task image: {src}")
        dst = output_dir / f"input_{src.name}"
        shutil.copy2(src, dst)
        copied_names.append(dst.name)
        b64 = base64.b64encode(src.read_bytes()).decode("ascii")
        mime = "image/jpeg" if src.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    return blocks, copied_names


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
    mod = load_task_module(task)
    prompt_text = task.prompt
    prompt_context: dict[str, Any] = {}

    if task.prompt_generator:
        generator = getattr(mod, task.prompt_generator)
        generated = generator(seed=seed) if "seed" in inspect.signature(generator).parameters else generator()
        if isinstance(generated, tuple):
            prompt_text, prompt_context = generated
        else:
            prompt_text = str(generated)

    if task.min_context_window > model_cfg.capabilities.context_window:
        raise ValueError(f"Task requires a context window of at least {task.min_context_window} tokens")
    if task.input_images and not model_cfg.capabilities.vision:
        raise ValueError("Model does not support vision inputs")
    if task.tools_schema and not model_cfg.capabilities.tools:
        raise ValueError("Model does not support tool calls")
    user_content, copied_inputs = _build_initial_user_content(task, prompt_text, output_dir)
    messages: list[dict[str, Any]] = []
    if task.system_prompt:
        messages.append({"role": "system", "content": task.system_prompt})
    messages.append({"role": "user", "content": user_content})

    turns: list[TurnTrace] = []
    total_usage = TokenUsage()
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
        if first_ttft is None and resp.ttft_seconds is not None:
            first_ttft = resp.ttft_seconds
        if resp.tokens_per_second is not None:
            last_tps = resp.tokens_per_second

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
            turns.append(TurnTrace(turn=turn_idx, role="assistant", content=resp.content,
                                   tool_calls=resp.tool_calls, latency_seconds=resp.latency_seconds))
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
    incomplete = last_finish_reason == "length" or exhausted or (
        not extracted.strip() and task.artifact_type != "tool_calls"
    )
    verification = None
    if not error_msg and incomplete:
        verification = VerificationResult(
            verifier="completion", passed=False if "auto" in task.eval_modes else None, score=0,
            summary="Response truncated, empty or missing a final turn",
        )
    elif not error_msg:
        verification = await asyncio.to_thread(
            run_deterministic_verifier, task, final_content, extracted, turns, prompt_context,
        )
        if verification and verification.verifier == "task_verify_error":
            error_msg = verification.summary

    browser_render = None
    if (
        enable_browser
        and not incomplete and error_msg is None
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
            viewport=(960, 600) if task.input_images else (1440, 900) if task.suite == "webdev" else (1280, 800),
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
    result.final_score = _compute_final_score(result)
    return result


async def _run_one_trial(provider, model_cfg, task, output_dir, **options) -> TaskRunResult:
    try:
        return await _generate_trial(provider, model_cfg, task, output_dir, **options)
    except Exception as exc:
        return TaskRunResult(
            task_id=task.id, task_title=task.title, suite=task.suite, difficulty=task.difficulty,
            artifact_type=task.artifact_type, model_name=model_cfg.name, model_id=model_cfg.model,
            status="error", error=f"{type(exc).__name__}: {exc}",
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
) -> TaskRunResult:
    """Execute 1 or N trials for a (model, task) pair and persist `result.json`."""
    if trials < 1:
        raise ValueError("Trials must be positive")
    results = []
    for k in range(1, trials + 1):
        directory = output_dir if trials == 1 else output_dir / f"trial_{k}"
        res = await _run_one_trial(
            provider=provider, model_cfg=model_cfg, task=task, output_dir=directory,
            enable_browser=enable_browser, judge_providers=judge_providers,
            judge_mode=judge_mode, seed=seed,
        )
        (directory / "result.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
        results.append(res)
    return results[0] if trials == 1 else _aggregate_trials(results, output_dir)


def _aggregate_trials(trial_results: list[TaskRunResult], output_dir: Path) -> TaskRunResult:
    trial_summaries = [
        {
            "trial": k,
            "status": r.status,
            "error": r.error,
            "final_score": r.final_score,
            "passed": r.verification.passed if r.verification else None,
            "judge_score": r.judge.overall_score if r.judge and not r.judge.error else None,
            "latency_seconds": r.latency_seconds,
            "completion_tokens": r.usage.completion_tokens,
            "tokens_per_second": r.tokens_per_second,
            "truncated": r.truncated,
        }
        for k, r in enumerate(trial_results, 1)
    ]
    # Promote the best trial's artifacts to the top-level task folder for Studio display
    best_idx = max(
        range(len(trial_results)),
        key=lambda i: (trial_results[i].status == "completed", trial_results[i].final_score is not None,
                       trial_results[i].final_score or 0),
    )
    best = trial_results[best_idx].model_copy(deep=True)
    best.display_trial = best_idx + 1
    best_dir = output_dir / f"trial_{best_idx + 1}"
    for f in best_dir.iterdir():
        if f.is_file() and f.name != "result.json":
            shutil.copy2(f, output_dir / f.name)

    scores = [r.final_score for r in trial_results if r.final_score is not None]
    pass_flags = [r.verification.passed for r in trial_results if r.verification and r.verification.passed is not None]

    best.trials = trial_summaries
    best.final_score = None
    if len(scores) == len(trial_results):
        best.trial_mean_score = round(statistics.mean(scores), 3)
        best.trial_std_score = round(statistics.pstdev(scores), 3) if len(scores) > 1 else 0.0
        best.final_score = best.trial_mean_score
    if len(pass_flags) == len(trial_results):
        best.pass_at_k = any(pass_flags)
        best.trial_pass_rate = round(sum(1 for x in pass_flags if x) / len(pass_flags), 3)

    (output_dir / "result.json").write_text(best.model_dump_json(indent=2), encoding="utf-8")
    return best


async def judge_saved_task(
    path: Path, task: TaskDefinition, providers: list[tuple[str, BaseProvider]], only_unjudged: bool,
) -> TaskRunResult:
    """Grade every saved trial, then rebuild the summary and its displayed example."""
    root = TaskRunResult.model_validate_json(path.read_text())
    paths = [path.parent / f"trial_{t['trial']}" / "result.json" for t in root.trials] or [path]
    results = []
    for file in paths:
        result = TaskRunResult.model_validate_json(file.read_text())
        results.append(result)
        if result.status == "error" or result.truncated or (only_unjudged and result.judge and not result.judge.error):
            continue
        result.judge = await evaluate_with_judge_panel(
            judge_providers=providers, task=task, prompt_used=result.prompt_used,
            raw_content=result.raw_content, extracted_artifact=result.extracted_artifact,
            verification=result.verification, browser_render=result.browser_render, output_dir=file.parent,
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
) -> tuple[Path, list[TaskRunResult]]:
    """Run all (model, task) combinations with bounded concurrency and persist RunManifest."""
    if len({m.name for m in models}) != len(models):
        raise ValueError("Duplicate model folders. Run aliases of the same model separately.")
    if len({t.id for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task ID")
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_id = run_id or f"run_{ts}"
    run_dir = runs_dir / run_id
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Run ID must be a single folder name")
    run_dir.mkdir(parents=True, exist_ok=False)

    judge_cfgs = judge_model_cfgs or []
    manifest = RunManifest(
        run_id=run_id,
        seed=seed,
        challenge_pairs={t.id: t.challenge_of for t in tasks if t.challenge_of},
        task_fingerprints={t.id: _task_fingerprint(t) for t in tasks},
        model_ids={m.name: m.model for m in models},
        output_budgets={m.name: {t.id: t.max_tokens or m.defaults.max_tokens for t in tasks} for m in models},
        models=[m.name for m in models],
        suites=sorted({t.suite for t in tasks}),
        task_ids=[t.id for t in tasks],
        trials=trials,
        judge_models=[j.name for j in judge_cfgs],
    )
    (run_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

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
            )
            if on_task_complete:
                on_task_complete(res)
            return res

    coros = [_worker(m, t) for m in models for t in tasks]
    results = await asyncio.gather(*coros)
    return run_dir, results
