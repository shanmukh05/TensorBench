"""Hybrid Batch + Sync evaluation runner and Gemini Batch VLM Judge.

Supports:
- OpenAI Batch API (`POST /v1/files` + `POST /v1/batches`) for single-turn tasks (50% off)
- OpenRouter Batch API (`POST /api/v1/batches`) for `:batch` models (50% off), with automatic sync fallback
- Async sync execution for multi-turn tool/conversation tasks and non-batch models
- Gemini Batch API (`POST /v1beta/models/{model}:batchGenerateContent`) for VLM/LLM judging (50% off)
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from harness.evaluators.deterministic import load_task_module, run_deterministic_verifier
from harness.evaluators.judge import (
    JUDGE_SYSTEM_PROMPT,
    _encode_image_data_uri,
    _extract_json_obj,
    _score,
    evaluate_with_llm_judge,
    should_judge_task,
)
from harness.extractor import build_strudel_url, extract_artifact, save_artifact
from harness.models_schema import (
    JudgeCriterionScore,
    JudgeResult,
    ModelConfig,
    ModelResponse,
    RunManifest,
    TaskDefinition,
    TaskRunResult,
    TokenUsage,
    ToolCallRecord,
    TurnTrace,
    VerificationResult,
)
from harness.providers import build_provider
from harness.providers.gemini_api import _content_to_gemini_parts
from harness.providers.openai_compat import _parse_json_args, _split_think_tags
from harness.registry import RUNS_DIR
from harness.runner import (
    _build_initial_user_content,
    _compute_final_score,
    _task_fingerprint,
    execute_single_task,
)


def _prepare_single_turn_task(
    task: TaskDefinition,
    output_dir: Path,
    seed: int = 0,
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[str]]:
    """Build exact prompt, prompt_context, messages, and copied vision inputs for a single-turn task."""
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
    user_content, copied_inputs = _build_initial_user_content(task, prompt_text, output_dir)
    messages: list[dict[str, Any]] = []
    if task.system_prompt:
        messages.append({"role": "system", "content": task.system_prompt})
    messages.append({"role": "user", "content": user_content})
    return prompt_text, prompt_context, messages, copied_inputs


def _build_chat_body(
    cfg: ModelConfig,
    task: TaskDefinition,
    messages: list[dict[str, Any]],
    *,
    for_batch: bool = True,
) -> dict[str, Any]:
    model_id = (cfg.batch_model or cfg.model) if for_batch else cfg.model
    eff_max = task.max_tokens or ((cfg.batch_max_tokens or cfg.defaults.max_tokens) if for_batch else cfg.defaults.max_tokens)
    body: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
    }
    if cfg.defaults.use_max_completion_tokens:
        body["max_completion_tokens"] = eff_max
    else:
        body["max_tokens"] = eff_max
    eff_temp = cfg.defaults.temperature if task.temperature is None else task.temperature
    if eff_temp is not None and not cfg.defaults.use_max_completion_tokens:
        body["temperature"] = eff_temp
    if cfg.defaults.top_p is not None:
        body["top_p"] = cfg.defaults.top_p
    if task.tools_schema:
        body["tools"] = task.tools_schema
        body["tool_choice"] = "auto"
    if cfg.defaults.extra_body:
        body.update(cfg.defaults.extra_body)
    return body


def _parse_chat_completion_body(body: dict[str, Any], latency: float = 0.0) -> ModelResponse:
    if not isinstance(body, dict):
        return ModelResponse(error=f"Invalid response body: {type(body).__name__}")
    if body.get("error"):
        return ModelResponse(error=str(body["error"]))
    choices = body.get("choices") or []
    if not choices:
        return ModelResponse(error=f"No choices returned: {str(body)[:300]}")
    ch = choices[0]
    msg = ch.get("message") or {}
    raw_content = msg.get("content") or ""
    if isinstance(raw_content, list):
        raw_content = "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in raw_content
        )
    raw_reasoning = (
        msg.get("reasoning_content")
        or msg.get("reasoning")
        or ""
    )
    if isinstance(raw_reasoning, list):
        raw_reasoning = "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in raw_reasoning
        )
    content, reasoning = _split_think_tags(str(raw_content), str(raw_reasoning))
    tcs: list[ToolCallRecord] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or ""
        tcs.append(
            ToolCallRecord(
                id=str(tc.get("id") or ""),
                name=str(fn.get("name") or ""),
                arguments=_parse_json_args(raw_args) if isinstance(raw_args, str) else (raw_args or {}),
                raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
            )
        )
    u = body.get("usage") or {}
    details = u.get("completion_tokens_details") or {}
    usage = TokenUsage(
        prompt_tokens=int(u.get("prompt_tokens") or 0),
        completion_tokens=int(u.get("completion_tokens") or 0),
        reasoning_tokens=int(details.get("reasoning_tokens") or u.get("reasoning_tokens") or 0),
        total_tokens=int(u.get("total_tokens") or 0),
    )
    finish_reason = str(ch.get("finish_reason") or "stop")
    return ModelResponse(
        content=content,
        reasoning=reasoning,
        tool_calls=tcs,
        finish_reason=finish_reason,
        usage=usage,
        latency_seconds=round(latency, 3),
    )


async def _run_openai_batch(
    cfg: ModelConfig,
    prepared: dict[str, tuple[TaskDefinition, Path, str, dict[str, Any], list[dict[str, Any]], list[str]]],
    job_state_file: Path,
    log: Callable[[str], None],
    poll_interval: int = 15,
) -> dict[str, ModelResponse]:
    """Submit or resume an OpenAI Batch API job and return `{task_id: ModelResponse}`."""
    headers = {"Authorization": f"Bearer {cfg.api_key}"}
    base_url = (cfg.base_url or "https://api.openai.com/v1").rstrip("/")
    job_state_file.parent.mkdir(parents=True, exist_ok=True)

    batch_id: str | None = None
    if job_state_file.is_file():
        saved = json.loads(job_state_file.read_text(encoding="utf-8"))
        if saved.get("batch_id") and saved.get("status") not in {"failed", "expired", "cancelled"}:
            batch_id = saved["batch_id"]
            log(f"  [OpenAI Batch] Resuming existing batch {batch_id} for {cfg.name}")

    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=120.0) as client:
        if not batch_id:
            lines: list[str] = []
            for tid, (task, _od, _pt, _ctx, msgs, _imgs) in prepared.items():
                body = _build_chat_body(cfg, task, msgs, for_batch=True)
                lines.append(
                    json.dumps(
                        {
                            "custom_id": f"tb__{tid}",
                            "method": "POST",
                            "url": "/v1/chat/completions",
                            "body": body,
                        }
                    )
                )
            jsonl_bytes = ("\n".join(lines) + "\n").encode("utf-8")
            up = await client.post(
                f"{base_url}/files",
                headers=headers,
                data={"purpose": "batch"},
                files={"file": (f"{cfg.name}_batch.jsonl", jsonl_bytes, "application/jsonl")},
            )
            if up.status_code >= 400:
                raise RuntimeError(f"OpenAI file upload HTTP {up.status_code}: {up.text[:400]}")
            file_id = up.json()["id"]
            cr = await client.post(
                f"{base_url}/batches",
                headers={**headers, "Content-Type": "application/json"},
                json={
                    "input_file_id": file_id,
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                    "metadata": {"harness": "tensorbench", "model": cfg.name},
                },
            )
            if cr.status_code >= 400:
                raise RuntimeError(f"OpenAI batch create HTTP {cr.status_code}: {cr.text[:400]}")
            batch = cr.json()
            batch_id = batch["id"]
            job_state_file.write_text(json.dumps(batch, indent=2), encoding="utf-8")
            log(f"  [OpenAI Batch] Submitted {batch_id} ({len(prepared)} tasks) for {cfg.name}")

        await asyncio.sleep(poll_interval)
        while True:
            try:
                st = await client.get(f"{base_url}/batches/{batch_id}", headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as net_exc:
                log(f"  [OpenRouter Batch] {cfg.name} {batch_id}: transient network error ({net_exc!r}), retrying...")
                await asyncio.sleep(poll_interval)
                continue
            if st.status_code in {404, 429, 500, 502, 503, 504}:
                log(f"  [OpenAI Batch] {cfg.name} {batch_id}: transient HTTP {st.status_code}, retrying...")
                await asyncio.sleep(poll_interval)
                continue
            if st.status_code >= 400:
                raise RuntimeError(f"OpenAI batch poll HTTP {st.status_code}: {st.text[:300]}")
            batch = st.json()
            job_state_file.write_text(json.dumps(batch, indent=2), encoding="utf-8")
            status = batch.get("status", "")
            rc = batch.get("request_counts") or {}
            log(
                f"  [OpenAI Batch] {cfg.name} {batch_id}: {status} "
                f"(done={rc.get('completed', 0)}/{rc.get('total', len(prepared))}, failed={rc.get('failed', 0)})"
            )
            if status == "completed":
                break
            if status in {"failed", "expired", "cancelled"}:
                raise RuntimeError(f"OpenAI batch {batch_id} ended with status={status}: {batch.get('errors')}")
            await asyncio.sleep(poll_interval)

        elapsed = time.perf_counter() - t0
        responses: dict[str, ModelResponse] = {}
        out_file_id = batch.get("output_file_id")
        if out_file_id:
            dl = await client.get(f"{base_url}/files/{out_file_id}/content", headers=headers)
            dl.raise_for_status()
            for line in dl.text.splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                cid = str(obj.get("custom_id") or "")
                tid = cid[4:] if cid.startswith("tb__") else cid
                err = obj.get("error")
                if err:
                    responses[tid] = ModelResponse(error=str(err))
                    continue
                resp_wrap = obj.get("response") or {}
                if resp_wrap.get("status_code", 200) >= 400:
                    responses[tid] = ModelResponse(
                        error=f"HTTP {resp_wrap.get('status_code')}: {str(resp_wrap.get('body'))[:300]}"
                    )
                else:
                    responses[tid] = _parse_chat_completion_body(resp_wrap.get("body") or {}, latency=elapsed / max(1, len(prepared)))

        err_file_id = batch.get("error_file_id")
        if err_file_id:
            edl = await client.get(f"{base_url}/files/{err_file_id}/content", headers=headers)
            if edl.status_code == 200:
                for line in edl.text.splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    cid = str(obj.get("custom_id") or "")
                    tid = cid[4:] if cid.startswith("tb__") else cid
                    if tid not in responses:
                        responses[tid] = ModelResponse(error=str(obj.get("error") or obj.get("response") or "Batch item error")[:400])
        return responses


async def _run_openrouter_batch(
    cfg: ModelConfig,
    prepared: dict[str, tuple[TaskDefinition, Path, str, dict[str, Any], list[dict[str, Any]], list[str]]],
    job_state_file: Path,
    log: Callable[[str], None],
    poll_interval: int = 15,
) -> dict[str, ModelResponse]:
    """Submit or resume an OpenRouter Batch API job and return `{task_id: ModelResponse}`."""
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
    }
    base_url = (cfg.base_url or "https://openrouter.ai/api/v1").rstrip("/")
    job_state_file.parent.mkdir(parents=True, exist_ok=True)

    batch_id: str | None = None
    if job_state_file.is_file():
        saved = json.loads(job_state_file.read_text(encoding="utf-8"))
        bid = saved.get("id") or (saved.get("data") or {}).get("id")
        st_val = saved.get("status") or (saved.get("data") or {}).get("status")
        if bid and st_val not in {"failed", "expired", "cancelled", "canceled"}:
            batch_id = bid
            log(f"  [OpenRouter Batch] Resuming existing batch {batch_id} for {cfg.name}")

    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=180.0) as client:
        if not batch_id:
            reqs = []
            for tid, (task, _od, _pt, _ctx, msgs, _imgs) in prepared.items():
                body = _build_chat_body(cfg, task, msgs, for_batch=True)
                body.pop("model", None)  # OpenRouter batch specifies model at top level before requests
                reqs.append({"custom_id": f"tb__{tid}", "body": body})
            # Crucial: endpoint & model MUST precede requests for OpenRouter's streaming parser!
            payload_str = json.dumps(
                {
                    "endpoint": "/v1/chat/completions",
                    "model": cfg.batch_model or cfg.model,
                    "requests": reqs,
                }
            )
            cr = await client.post(f"{base_url}/batches", headers=headers, content=payload_str.encode("utf-8"))
            if cr.status_code >= 400:
                raise RuntimeError(f"OpenRouter batch create HTTP {cr.status_code}: {cr.text[:400]}")
            batch = cr.json()
            job_state_file.write_text(json.dumps(batch, indent=2), encoding="utf-8")
            batch_id = batch.get("id") or (batch.get("data") or {}).get("id")
            if not batch_id:
                raise RuntimeError(f"OpenRouter batch create returned no id: {str(batch)[:300]}")
            log(f"  [OpenRouter Batch] Submitted {batch_id} ({len(prepared)} tasks) for {cfg.name}")

        await asyncio.sleep(poll_interval)
        while True:
            try:
                st = await client.get(f"{base_url}/batches/{batch_id}", headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as net_exc:
                log(f"  [OpenRouter Batch] {cfg.name} {batch_id}: transient network error ({net_exc!r}), retrying...")
                await asyncio.sleep(poll_interval)
                continue
            if st.status_code in {404, 429, 500, 502, 503, 504}:
                log(f"  [OpenRouter Batch] {cfg.name} {batch_id}: transient HTTP {st.status_code} (propagating), retrying...")
                await asyncio.sleep(poll_interval)
                continue
            if st.status_code >= 400:
                raise RuntimeError(f"OpenRouter batch poll HTTP {st.status_code}: {st.text[:300]}")
            batch = st.json()
            job_state_file.write_text(json.dumps(batch, indent=2), encoding="utf-8")
            info = batch.get("data") if isinstance(batch.get("data"), dict) else batch
            status = str(info.get("status") or "").lower()
            done_n = info.get("completed_requests") or (info.get("request_counts") or {}).get("completed", 0)
            tot_n = info.get("total_requests") or (info.get("request_counts") or {}).get("total", len(prepared))
            log(f"  [OpenRouter Batch] {cfg.name} {batch_id}: {status} ({done_n}/{tot_n})")
            if status in {"completed", "succeeded"}:
                break
            if status in {"failed", "expired", "cancelled", "canceled"}:
                raise RuntimeError(f"OpenRouter batch {batch_id} failed: {str(info)[:400]}")
            await asyncio.sleep(poll_interval)

        elapsed = time.perf_counter() - t0
        # Retrieve results (supports inline or paginated /results)
        items: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params = {"cursor": cursor} if cursor else {}
            res_r = await client.get(f"{base_url}/batches/{batch_id}/results", headers=headers, params=params)
            if res_r.status_code >= 400:
                raise RuntimeError(f"OpenRouter batch results HTTP {res_r.status_code}: {res_r.text[:300]}")
            ct = res_r.headers.get("content-type", "")
            if "jsonl" in ct or (res_r.text.lstrip().startswith("{") and "\n{" in res_r.text):
                for ln in res_r.text.splitlines():
                    if ln.strip():
                        items.append(json.loads(ln))
                break
            j = res_r.json()
            page = j.get("results") or j.get("data") or []
            if isinstance(page, list):
                items.extend(page)
            cursor = j.get("next_cursor")
            if not cursor or not j.get("has_more"):
                break

        responses: dict[str, ModelResponse] = {}
        for obj in items:
            cid = str(obj.get("custom_id") or "")
            tid = cid[4:] if cid.startswith("tb__") else cid
            if obj.get("error"):
                responses[tid] = ModelResponse(error=str(obj["error"])[:400])
                continue
            resp_wrap = obj.get("response") or obj
            body = resp_wrap.get("body") if isinstance(resp_wrap, dict) and "body" in resp_wrap else resp_wrap
            if isinstance(resp_wrap, dict) and resp_wrap.get("status_code", 200) >= 400:
                responses[tid] = ModelResponse(error=f"HTTP {resp_wrap.get('status_code')}: {str(body)[:300]}")
            else:
                responses[tid] = _parse_chat_completion_body(body or {}, latency=elapsed / max(1, len(prepared)))
        return responses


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

    incomplete = last_finish_reason == "length" or (not extracted.strip() and task.artifact_type != "tool_calls")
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
            viewport=(960, 600) if task.input_images else (1440, 900) if task.suite == "webdev" else (1280, 800),
        )

    res = TaskRunResult(
        task_id=task.id,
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
    res.final_score = _compute_final_score(res)
    (output_dir / "result.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
    return res


def _build_gemini_judge_request(
    task: TaskDefinition,
    res: TaskRunResult,
    output_dir: Path,
    judge_cfg: ModelConfig,
) -> dict[str, Any]:
    """Build one Gemini `GenerateContentRequest` identical to `evaluate_with_llm_judge`."""
    rubric_lines = "\n".join(f"- {r}" for r in task.rubric) or "- Overall task completion, accuracy, and craft"
    artifact_preview = res.extracted_artifact or res.raw_content
    if len(artifact_preview) > 14000:
        artifact_preview = (
            artifact_preview[:9000]
            + f"\n\n... [TRUNCATED {len(artifact_preview) - 13000} CHARS] ...\n\n"
            + artifact_preview[-4000:]
        )
    prompt_preview = res.prompt_used if len(res.prompt_used) <= 4000 else (res.prompt_used[:3000] + "\n...[truncated]...")
    verif_block = "None"
    if res.verification:
        verif_block = (
            f"verifier={res.verification.verifier}, passed={res.verification.passed}, "
            f"score={res.verification.score}, summary={res.verification.summary}"
        )
    render_block = "Not rendered"
    attached_images: list[tuple[str, Path]] = []
    br = res.browser_render
    if br:
        render_block = (
            f"rendered={br.rendered}, non_blank={br.non_blank}, "
            f"frame_changed={br.frame_changed}, interactions={br.interactions}, "
            f"console_errors={br.console_errors[:5]}, page_errors={br.page_errors[:5]}"
        )
        for label, fname in (
            ("Desktop render screenshot", br.screenshot_path),
            ("Animation frame 2 (+1.4s)", br.frame2_screenshot_path),
            ("Mobile viewport (390px) screenshot", br.mobile_screenshot_path),
        ):
            if fname and (output_dir / fname).is_file():
                attached_images.append((label, output_dir / fname))
    if task.input_images and task.task_dir:
        for rel in task.input_images:
            ref_p = task.task_dir / rel
            if ref_p.is_file():
                attached_images.insert(0, (f"Reference input image ({rel})", ref_p))

    user_text = (
        f"## Task: {task.title} (`{task.id}` | Suite: `{task.suite}` | Type: `{task.artifact_type}`)\n\n"
        f"### Task Prompt\n{task.system_prompt}\n{prompt_preview}\n\n"
        f"### Rubric Criteria\n{rubric_lines}\n\n"
        f"### Automated Verifier Telemetry\n{verif_block}\n"
        f"### Browser Render Telemetry\n{render_block}\n"
        f"### Attached Screenshots\n{', '.join(lbl for lbl, _ in attached_images) if attached_images else 'None (code/text only)'}\n\n"
        f"### Candidate Model Output\n```\n{artifact_preview}\n```\n\n"
        "Grade this output strictly according to the rubric and return JSON only."
    )
    if attached_images:
        user_content: Any = [{"type": "text", "text": user_text}]
        for lbl, img_path in attached_images:
            user_content.append({"type": "text", "text": f"[Image: {lbl}]"})
            user_content.append({"type": "image_url", "image_url": {"url": _encode_image_data_uri(img_path)}})
    else:
        user_content = user_text

    return {
        "systemInstruction": {"parts": [{"text": JUDGE_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": _content_to_gemini_parts(user_content)}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": max(16384, judge_cfg.defaults.max_tokens),
            "responseMimeType": "application/json",
        },
    }


def _parse_gemini_judge_response(
    judge_model_name: str,
    resp_obj: dict[str, Any],
    visually_judged: bool,
) -> JudgeResult:
    if resp_obj.get("error"):
        return JudgeResult(
            judge_model=judge_model_name,
            overall_score=0.0,
            normalized_score=0.0,
            visually_judged=visually_judged,
            error=str(resp_obj["error"])[:400],
        )
    cand = ((resp_obj.get("candidates") or [{}])[0] or {})
    parts = ((cand.get("content") or {}).get("parts") or [])
    text_parts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought")]
    content = "\n".join(text_parts).strip()
    try:
        parsed = _extract_json_obj(content)
        overall = _score(parsed["overall_score"])
        criteria = [
            JudgeCriterionScore(
                criterion=str(c.get("criterion", "")),
                score=_score(c["score"]),
                comment=str(c.get("comment", "")),
            )
            for c in parsed.get("criteria", [])
            if isinstance(c, dict)
        ]
        return JudgeResult(
            judge_model=judge_model_name,
            overall_score=round(overall, 2),
            normalized_score=round(overall / 10.0, 3),
            visually_judged=visually_judged,
            summary=str(parsed.get("summary", "")),
            strengths=[str(s) for s in parsed.get("strengths", [])],
            weaknesses=[str(w) for w in parsed.get("weaknesses", [])],
            criteria=criteria,
        )
    except Exception as exc:
        return JudgeResult(
            judge_model=judge_model_name,
            overall_score=0.0,
            normalized_score=0.0,
            visually_judged=visually_judged,
            error=f"Judge JSON parse error: {exc} | raw={content[:240]}",
        )


async def run_gemini_batch_judge(
    run_dir: Path,
    judge_cfg: ModelConfig,
    tasks_by_id: dict[str, TaskDefinition],
    *,
    judge_mode: str = "subjective",
    only_unjudged: bool = True,
    models_filter: set[str] | None = None,
    log: Callable[[str], None] = print,
    poll_interval: int = 15,
) -> tuple[int, int]:
    """Batch-judge all eligible saved results in `run_dir` via Gemini Batch API (`batchGenerateContent`)."""
    items: list[tuple[str, Path, TaskDefinition, TaskRunResult, bool, dict[str, Any]]] = []
    for rf in sorted(run_dir.glob("*/*/result.json")):
        res = TaskRunResult.model_validate_json(rf.read_text(encoding="utf-8"))
        if models_filter and res.model_name not in models_filter:
            continue
        if res.status == "error" or res.truncated:
            continue
        if only_unjudged and res.judge and not res.judge.error:
            continue
        task = tasks_by_id.get(res.task_id)
        if not task or not should_judge_task(task, judge_mode):
            continue
        if "render" in task.eval_modes:
            br = res.browser_render
            if not br or not br.rendered or not br.screenshot_path or not (rf.parent / br.screenshot_path).is_file():
                continue
        key = f"{res.model_name}__{res.task_id}"
        req_obj = _build_gemini_judge_request(task, res, rf.parent, judge_cfg)
        vis_flag = any(
            isinstance(p, dict) and "inlineData" in p
            for p in req_obj["contents"][0]["parts"]
        )
        items.append((key, rf, task, res, vis_flag, req_obj))

    if not items:
        log("[Gemini Batch Judge] No unjudged tasks found.")
        return 0, 0

    # Chunk payloads cleanly under 14 MB (Gemini inline batch limit is 20 MB)
    chunks: list[list[tuple[str, Path, TaskDefinition, TaskRunResult, bool, dict[str, Any]]]] = []
    cur: list[Any] = []
    cur_bytes = 0
    for item in items:
        est = len(json.dumps(item[5]).encode("utf-8"))
        if cur and cur_bytes + est > 13_500_000:
            chunks.append(cur)
            cur, cur_bytes = [], 0
        cur.append(item)
        cur_bytes += est
    if cur:
        chunks.append(cur)

    log(f"[Gemini Batch Judge] Submitting {len(items)} judge request(s) in {len(chunks)} chunk(s) to {judge_cfg.batch_model or judge_cfg.model}")

    base_url = (judge_cfg.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    headers = {
        "x-goog-api-key": judge_cfg.api_key or "",
        "Content-Type": "application/json",
    }
    model_id = judge_cfg.batch_model or judge_cfg.model
    jobs_dir = run_dir / "_batch_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    judge_prov = build_provider(judge_cfg)
    succeeded = 0
    failed = 0

    async with httpx.AsyncClient(timeout=180.0) as client:
        op_chunks: list[tuple[str, list[Any], Path]] = []
        for idx, ch in enumerate(chunks, start=1):
            import hashlib
            ch_sig = hashlib.sha256("|".join(it[0] for it in ch).encode("utf-8")).hexdigest()[:10]
            state_path = jobs_dir / f"gemini_judge_{run_dir.name}_{ch_sig}_c{idx}.json"
            op_name: str | None = None
            if state_path.is_file():
                saved = json.loads(state_path.read_text(encoding="utf-8"))
                if saved.get("name") and not saved.get("error"):
                    op_name = saved["name"]
                    log(f"  [Gemini Batch Judge] Resuming chunk {idx}: {op_name}")
            if not op_name:
                payload = {
                    "batch": {
                        "display_name": f"tensorbench-judge-{run_dir.name}-{ch_sig}-c{idx}",
                        "inputConfig": {
                            "requests": {
                                "requests": [
                                    {"request": it[5], "metadata": {"key": it[0]}}
                                    for it in ch
                                ]
                            }
                        },
                    }
                }
                r = await client.post(
                    f"{base_url}/models/{model_id}:batchGenerateContent",
                    headers=headers,
                    json=payload,
                )
                if r.status_code >= 400:
                    raise RuntimeError(f"Gemini batch create HTTP {r.status_code}: {r.text[:400]}")
                op = r.json()
                op_name = op["name"]
                state_path.write_text(json.dumps(op, indent=2), encoding="utf-8")
                log(f"  [Gemini Batch Judge] Submitted chunk {idx}/{len(chunks)} ({len(ch)} tasks): {op_name}")
            op_chunks.append((op_name, ch, state_path))

        # Poll all judge chunks until done
        for idx, (op_name, ch, state_path) in enumerate(op_chunks, start=1):
            await asyncio.sleep(poll_interval)
            while True:
                r = await client.get(f"{base_url}/{op_name}", headers=headers)
                if r.status_code in {404, 429, 500, 502, 503, 504}:
                    log(f"  [Gemini Batch Judge] Chunk {idx} transient HTTP {r.status_code}, retrying...")
                    await asyncio.sleep(poll_interval)
                    continue
                if r.status_code >= 400:
                    raise RuntimeError(f"Gemini batch poll HTTP {r.status_code}: {r.text[:300]}")
                op = r.json()
                state_path.write_text(json.dumps(op, indent=2), encoding="utf-8")
                st = (op.get("metadata") or {}).get("state", "UNKNOWN")
                log(f"  [Gemini Batch Judge] Chunk {idx}/{len(op_chunks)} ({op_name}): done={op.get('done')} state={st}")
                if op.get("done"):
                    break
                await asyncio.sleep(poll_interval)

            resp_root = op.get("response") or {}
            inlined = (
                (resp_root.get("inlinedResponses") or {}).get("inlinedResponses")
                or (op.get("dest") or {}).get("inlinedResponses")
                or []
            )
            by_key: dict[str, dict[str, Any]] = {}
            for pos, entry in enumerate(inlined):
                k = (entry.get("metadata") or {}).get("key")
                if not k and pos < len(ch):
                    k = ch[pos][0]
                if k:
                    by_key[k] = entry

            for key, rf, task, res, vis_flag, _req in ch:
                entry = by_key.get(key)
                if entry and entry.get("response"):
                    jr = _parse_gemini_judge_response(judge_cfg.name, entry["response"], vis_flag)
                else:
                    jr = JudgeResult(
                        judge_model=judge_cfg.name,
                        overall_score=0.0,
                        normalized_score=0.0,
                        visually_judged=vis_flag,
                        error=str((entry or {}).get("error") or "Missing response in Gemini batch output"),
                    )

                # Clean 1-shot sync fallback if an individual batch item had an error/JSON issue
                if jr.error:
                    log(f"  [Gemini Judge Retry] {key}: {jr.error[:120]}")
                    jr = await evaluate_with_llm_judge(
                        judge_prov,
                        judge_cfg.name,
                        task,
                        res.prompt_used,
                        res.raw_content,
                        res.extracted_artifact,
                        res.verification,
                        res.browser_render,
                        rf.parent,
                    )

                res.judge = jr
                res.final_score = _compute_final_score(res)
                rf.write_text(res.model_dump_json(indent=2), encoding="utf-8")
                if jr.error:
                    failed += 1
                else:
                    succeeded += 1

    log(f"[Gemini Batch Judge] Complete: {succeeded} succeeded, {failed} failed.")
    return succeeded, failed


def _build_openai_judge_messages(
    task: TaskDefinition,
    res: TaskRunResult,
    output_dir: Path,
    *,
    public_image_base_url: str | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Build OpenAI/OpenRouter multimodal judge messages identical to `evaluate_with_llm_judge`.

    When `public_image_base_url` is provided (e.g. a Hugging Face Dataset resolve URL pointing
    to `<repo>/resolve/main/<ModelName>/<run_id>/<task_id>`), screenshots and copied input images
    are referenced by public HTTPS URL instead of base64 data URIs (required by OpenRouter Batch).
    """
    rubric_lines = "\n".join(f"- {r}" for r in task.rubric) or "- Overall task completion, accuracy, and craft"
    artifact_preview = res.extracted_artifact or res.raw_content
    if len(artifact_preview) > 14000:
        artifact_preview = (
            artifact_preview[:9000]
            + f"\n\n... [TRUNCATED {len(artifact_preview) - 13000} CHARS] ...\n\n"
            + artifact_preview[-4000:]
        )
    prompt_preview = res.prompt_used if len(res.prompt_used) <= 4000 else (res.prompt_used[:3000] + "\n...[truncated]...")
    verif_block = "None"
    if res.verification:
        verif_block = (
            f"verifier={res.verification.verifier}, passed={res.verification.passed}, "
            f"score={res.verification.score}, summary={res.verification.summary}"
        )
    render_block = "Not rendered"
    attached_images: list[tuple[str, str]] = []  # (label, url_or_data_uri)
    br = res.browser_render
    base = public_image_base_url.rstrip("/") if public_image_base_url else None
    if br:
        render_block = (
            f"rendered={br.rendered}, non_blank={br.non_blank}, "
            f"frame_changed={br.frame_changed}, interactions={br.interactions}, "
            f"console_errors={br.console_errors[:5]}, page_errors={br.page_errors[:5]}"
        )
        for label, fname in (
            ("Desktop render screenshot", br.screenshot_path),
            ("Animation frame 2 (+1.4s)", br.frame2_screenshot_path),
            ("Mobile viewport (390px) screenshot", br.mobile_screenshot_path),
        ):
            if fname and (output_dir / fname).is_file():
                url = f"{base}/{fname}" if base else _encode_image_data_uri(output_dir / fname)
                attached_images.append((label, url))
    if task.input_images and task.task_dir:
        for idx, rel in enumerate(task.input_images):
            copied_name = res.input_images[idx] if idx < len(res.input_images) else None
            if base and copied_name and (output_dir / copied_name).is_file():
                attached_images.insert(0, (f"Reference input image ({rel})", f"{base}/{copied_name}"))
            else:
                ref_p = task.task_dir / rel
                if ref_p.is_file():
                    attached_images.insert(0, (f"Reference input image ({rel})", _encode_image_data_uri(ref_p)))

    user_text = (
        f"## Task: {task.title} (`{task.id}` | Suite: `{task.suite}` | Type: `{task.artifact_type}`)\n\n"
        f"### Task Prompt\n{task.system_prompt}\n{prompt_preview}\n\n"
        f"### Rubric Criteria\n{rubric_lines}\n\n"
        f"### Automated Verifier Telemetry\n{verif_block}\n"
        f"### Browser Render Telemetry\n{render_block}\n"
        f"### Attached Screenshots\n{', '.join(lbl for lbl, _ in attached_images) if attached_images else 'None (code/text only)'}\n\n"
        f"### Candidate Model Output\n```\n{artifact_preview}\n```\n\n"
        "Grade this output strictly according to the rubric and return JSON only."
    )
    if attached_images:
        user_content: Any = [{"type": "text", "text": user_text}]
        for lbl, img_url in attached_images:
            user_content.append({"type": "text", "text": f"[Image: {lbl}]"})
            user_content.append({"type": "image_url", "image_url": {"url": img_url}})
    else:
        user_content = user_text

    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ], bool(attached_images)


def _upload_judge_images_to_hf(
    run_dir: Path,
    hf_repo: str,
    selected_items: list[tuple[Path, TaskRunResult]],
    log: Callable[[str], None] = print,
) -> str:
    """Upload screenshots/input images for pending OpenRouter Batch Judge items to HF without touching index.json."""
    import os
    import shutil
    import tempfile
    from dotenv import load_dotenv
    from huggingface_hub import HfApi
    from harness.registry import ROOT_DIR

    load_dotenv(ROOT_DIR / ".env.local", override=False)
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN required to stage public screenshot URLs for OpenRouter Batch Judge.")
    api = HfApi(token=token.strip())
    repo_id = hf_repo if "/" in hf_repo else f"{api.whoami()['name']}/{hf_repo}"

    count = 0
    with tempfile.TemporaryDirectory(prefix="tb_or_judge_imgs_") as tmp:
        stage = Path(tmp)
        for rf, res in selected_items:
            task_dir = rf.parent
            fnames: list[str] = []
            br = res.browser_render
            if br:
                for fn in (br.screenshot_path, br.frame2_screenshot_path, br.mobile_screenshot_path):
                    if fn and (task_dir / fn).is_file():
                        fnames.append(fn)
            for fn in res.input_images:
                if fn and (task_dir / fn).is_file():
                    fnames.append(fn)
            if not fnames:
                continue
            dest = stage / res.model_name / run_dir.name / res.task_id
            dest.mkdir(parents=True, exist_ok=True)
            for fn in fnames:
                shutil.copy2(task_dir / fn, dest / fn)
                count += 1
        if count:
            log(f"[OpenRouter Batch Judge] Staging {count} screenshot(s) to https://huggingface.co/datasets/{repo_id} (index.json untouched)...")
            api.upload_folder(
                folder_path=str(stage),
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Stage screenshots for OpenRouter Batch Judge ({run_dir.name})",
            )
    return repo_id


async def run_openrouter_batch_judge(
    run_dir: Path,
    judge_cfg: ModelConfig,
    tasks_by_id: dict[str, TaskDefinition],
    *,
    judge_mode: str = "subjective",
    only_unjudged: bool = True,
    models_filter: set[str] | None = None,
    hf_image_repo: str | None = None,
    log: Callable[[str], None] = print,
    poll_interval: int = 15,
) -> tuple[int, int]:
    """Batch-judge eligible saved results in `run_dir` via OpenRouter Batch API (`google/gemini-4-neon:batch`)."""
    raw_candidates: list[tuple[str, Path, TaskDefinition, TaskRunResult]] = []
    for rf in sorted(run_dir.glob("*/*/result.json")):
        res = TaskRunResult.model_validate_json(rf.read_text(encoding="utf-8"))
        if models_filter and res.model_name not in models_filter:
            continue
        if res.status == "error" or res.truncated:
            continue
        if only_unjudged and res.judge and not res.judge.error:
            continue
        task = tasks_by_id.get(res.task_id)
        if not task or not should_judge_task(task, judge_mode):
            continue
        if "render" in task.eval_modes:
            br = res.browser_render
            if not br or not br.rendered or not br.screenshot_path or not (rf.parent / br.screenshot_path).is_file():
                continue
        key = f"{res.model_name}__{res.task_id}"
        raw_candidates.append((key, rf, task, res))

    if not raw_candidates:
        log("[OpenRouter Batch Judge] No unjudged tasks found.")
        return 0, 0

    resolved_hf_repo: str | None = None
    if hf_image_repo:
        resolved_hf_repo = await asyncio.to_thread(
            _upload_judge_images_to_hf,
            run_dir,
            hf_image_repo,
            [(rf, res) for _k, rf, _t, res in raw_candidates],
            log,
        )

    items: list[tuple[str, Path, TaskDefinition, TaskRunResult, bool, list[dict[str, Any]]]] = []
    for key, rf, task, res in raw_candidates:
        pub_base = (
            f"https://huggingface.co/datasets/{resolved_hf_repo}/resolve/main/{res.model_name}/{run_dir.name}/{res.task_id}"
            if resolved_hf_repo
            else None
        )
        msgs, vis_flag = _build_openai_judge_messages(task, res, rf.parent, public_image_base_url=pub_base)
        items.append((key, rf, task, res, vis_flag, msgs))

    # Group by candidate model so each batch stays small (~25 tasks) & avoids large credit pre-holds
    by_model: dict[str, list[Any]] = {}
    for it in items:
        by_model.setdefault(it[3].model_name, []).append(it)

    judge_prov = build_provider(judge_cfg)
    jobs_dir = run_dir / "_batch_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {judge_cfg.api_key}", "Content-Type": "application/json"}
    base_url = (judge_cfg.base_url or "https://openrouter.ai/api/v1").rstrip("/")
    max_tok = judge_cfg.batch_max_tokens or judge_cfg.defaults.max_tokens
    succeeded = 0
    failed = 0

    async with httpx.AsyncClient(timeout=180.0) as client:
        for m_name, group in by_model.items():
            state_file = jobs_dir / f"or_judge_{m_name}.json"
            batch_id: str | None = None
            if state_file.is_file():
                saved = json.loads(state_file.read_text(encoding="utf-8"))
                bid = saved.get("id") or (saved.get("data") or {}).get("id")
                st_val = saved.get("status") or (saved.get("data") or {}).get("status")
                if bid and st_val not in {"failed", "expired", "cancelled", "canceled"}:
                    batch_id = bid
                    log(f"  [OpenRouter Batch Judge] Resuming {batch_id} for {m_name}")

            if not batch_id:
                reqs = [
                    {
                        "custom_id": f"tbj__{it[0]}",
                        "body": {
                            "messages": it[5],
                            "temperature": 0.1,
                            "max_tokens": max_tok,
                            "response_format": {"type": "json_object"},
                        },
                    }
                    for it in group
                ]
                payload_str = json.dumps(
                    {
                        "endpoint": "/v1/chat/completions",
                        "model": judge_cfg.batch_model or judge_cfg.model,
                        "requests": reqs,
                    }
                )
                cr = await client.post(f"{base_url}/batches", headers=headers, content=payload_str.encode("utf-8"))
                if cr.status_code >= 400:
                    log(f"  [OpenRouter Batch Judge] Create failed for {m_name} (HTTP {cr.status_code}: {cr.text[:220]}); falling back to sync judge")
                    for _key, rf, task, res, _vf, _msgs in group:
                        jr = await evaluate_with_llm_judge(
                            judge_prov, judge_cfg.name, task, res.prompt_used, res.raw_content,
                            res.extracted_artifact, res.verification, res.browser_render, rf.parent,
                        )
                        res.judge = jr
                        res.final_score = _compute_final_score(res)
                        rf.write_text(res.model_dump_json(indent=2), encoding="utf-8")
                        if jr.error:
                            failed += 1
                        else:
                            succeeded += 1
                    continue
                batch = cr.json()
                state_file.write_text(json.dumps(batch, indent=2), encoding="utf-8")
                batch_id = batch.get("id") or (batch.get("data") or {}).get("id")
                log(f"  [OpenRouter Batch Judge] Submitted {batch_id} ({len(group)} tasks) for {m_name}")

            await asyncio.sleep(poll_interval)
            while True:
                try:
                    st = await client.get(f"{base_url}/batches/{batch_id}", headers=headers)
                except (httpx.TimeoutException, httpx.TransportError) as net_exc:
                    log(f"  [OpenRouter Batch Judge] {m_name} {batch_id}: transient network error ({net_exc!r}), retrying...")
                    await asyncio.sleep(poll_interval)
                    continue
                if st.status_code in {404, 429, 500, 502, 503, 504}:
                    log(f"  [OpenRouter Batch Judge] {m_name} {batch_id}: transient HTTP {st.status_code}, retrying...")
                    await asyncio.sleep(poll_interval)
                    continue
                st.raise_for_status()
                batch = st.json()
                state_file.write_text(json.dumps(batch, indent=2), encoding="utf-8")
                info = batch.get("data") if isinstance(batch.get("data"), dict) else batch
                status = str(info.get("status") or "").lower()
                log(f"  [OpenRouter Batch Judge] {m_name} {batch_id}: {status}")
                if status in {"completed", "succeeded"}:
                    break
                if status in {"failed", "expired", "cancelled", "canceled"}:
                    raise RuntimeError(f"OpenRouter judge batch {batch_id} failed: {str(info)[:300]}")
                await asyncio.sleep(poll_interval)

            raw_items: list[dict[str, Any]] = []
            cursor: str | None = None
            while True:
                params = {"cursor": cursor} if cursor else {}
                rr = await client.get(f"{base_url}/batches/{batch_id}/results", headers=headers, params=params)
                rr.raise_for_status()
                ct = rr.headers.get("content-type", "")
                if "jsonl" in ct or (rr.text.lstrip().startswith("{") and "\n{" in rr.text):
                    for ln in rr.text.splitlines():
                        if ln.strip():
                            raw_items.append(json.loads(ln))
                    break
                j = rr.json()
                page = j.get("results") or j.get("data") or []
                if isinstance(page, list):
                    raw_items.extend(page)
                cursor = j.get("next_cursor")
                if not cursor or not j.get("has_more"):
                    break

            by_key: dict[str, ModelResponse] = {}
            for obj in raw_items:
                cid = str(obj.get("custom_id") or "")
                k = cid[5:] if cid.startswith("tbj__") else cid
                if obj.get("error"):
                    by_key[k] = ModelResponse(error=str(obj["error"])[:300])
                else:
                    wrap = obj.get("response") or obj
                    body = wrap.get("body") if isinstance(wrap, dict) and "body" in wrap else wrap
                    by_key[k] = _parse_chat_completion_body(body or {})

            for key, rf, task, res, vis_flag, _msgs in group:
                mr = by_key.get(key)
                if mr and not mr.error:
                    try:
                        parsed = _extract_json_obj(mr.content)
                        overall = _score(parsed["overall_score"])
                        criteria = [
                            JudgeCriterionScore(
                                criterion=str(c.get("criterion", "")),
                                score=_score(c["score"]),
                                comment=str(c.get("comment", "")),
                            )
                            for c in parsed.get("criteria", [])
                            if isinstance(c, dict)
                        ]
                        jr = JudgeResult(
                            judge_model="Gemini4NeonJudge",
                            overall_score=round(overall, 2),
                            normalized_score=round(overall / 10.0, 3),
                            visually_judged=vis_flag,
                            summary=str(parsed.get("summary", "")),
                            strengths=[str(s) for s in parsed.get("strengths", [])],
                            weaknesses=[str(w) for w in parsed.get("weaknesses", [])],
                            criteria=criteria,
                        )
                    except Exception as exc:
                        jr = JudgeResult(
                            judge_model="Gemini4NeonJudge", overall_score=0.0, normalized_score=0.0,
                            visually_judged=vis_flag, error=f"Judge JSON parse error: {exc} | raw={mr.content[:200]}",
                        )
                else:
                    jr = JudgeResult(
                        judge_model="Gemini4NeonJudge", overall_score=0.0, normalized_score=0.0,
                        visually_judged=vis_flag, error=(mr.error if mr else "Missing batch result"),
                    )

                if jr.error:
                    log(f"  [OpenRouter Judge Retry] {key}: {jr.error[:120]}")
                    jr = await evaluate_with_llm_judge(
                        judge_prov, "Gemini4NeonJudge", task, res.prompt_used, res.raw_content,
                        res.extracted_artifact, res.verification, res.browser_render, rf.parent,
                    )

                res.judge = jr
                res.final_score = _compute_final_score(res)
                rf.write_text(res.model_dump_json(indent=2), encoding="utf-8")
                if jr.error:
                    failed += 1
                else:
                    succeeded += 1

    log(f"[OpenRouter Batch Judge] Complete: {succeeded} succeeded, {failed} failed.")
    return succeeded, failed


async def run_batch_judge(
    run_dir: Path,
    judge_cfg: ModelConfig,
    tasks_by_id: dict[str, TaskDefinition],
    *,
    judge_mode: str = "subjective",
    only_unjudged: bool = True,
    models_filter: set[str] | None = None,
    hf_image_repo: str | None = None,
    log: Callable[[str], None] = print,
    poll_interval: int = 15,
) -> tuple[int, int]:
    """Dispatch batch judging to Gemini Batch API or OpenRouter Batch API based on `judge_cfg.batch_api`."""
    if judge_cfg.batch_api == "openrouter":
        return await run_openrouter_batch_judge(
            run_dir, judge_cfg, tasks_by_id,
            judge_mode=judge_mode, only_unjudged=only_unjudged,
            models_filter=models_filter, hf_image_repo=hf_image_repo,
            log=log, poll_interval=poll_interval,
        )
    return await run_gemini_batch_judge(
        run_dir, judge_cfg, tasks_by_id,
        judge_mode=judge_mode, only_unjudged=only_unjudged,
        models_filter=models_filter, log=log, poll_interval=poll_interval,
    )


async def run_hybrid_batch_suite(
    models: list[ModelConfig],
    tasks: list[TaskDefinition],
    *,
    run_id: str,
    judge_cfg: ModelConfig | None = None,
    judge_mode: str = "subjective",
    enable_browser: bool = True,
    sync_concurrency: int = 4,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> Path:
    """Run all models via Batch API (for eligible single-turn tasks) + async sync (for multi-turn & non-batch models), then Gemini Batch Judge."""
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir = run_dir / "_batch_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    task_map = {t.id: t for t in tasks}
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        mf_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = RunManifest.model_validate(mf_data)
        for m in models:
            if m.name not in manifest.models:
                manifest.models.append(m.name)
            manifest.model_ids[m.name] = m.batch_model or m.model
            manifest.output_budgets[m.name] = {
                t.id: (t.max_tokens or m.batch_max_tokens or m.defaults.max_tokens) for t in tasks
            }
    else:
        manifest = RunManifest(
            run_id=run_id,
            models=[m.name for m in models],
            suites=sorted({t.suite for t in tasks}),
            task_ids=[t.id for t in tasks],
            seed=seed,
            challenge_pairs={t.id: t.challenge_of for t in tasks if t.challenge_of and t.challenge_of in task_map},
            task_fingerprints={t.id: _task_fingerprint(t) for t in tasks},
            output_budgets={
                m.name: {t.id: (t.max_tokens or m.batch_max_tokens or m.defaults.max_tokens) for t in tasks}
                for m in models
            },
            model_ids={m.name: (m.batch_model or m.model) for m in models},
            trials=1,
            judge_models=[judge_cfg.name] if judge_cfg else [],
        )
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    def _is_done(m_name: str, tid: str) -> bool:
        rf = run_dir / m_name / tid / "result.json"
        if not rf.is_file():
            return False
        try:
            d = json.loads(rf.read_text(encoding="utf-8"))
            return d.get("status") == "completed"
        except Exception:
            return False

    def _eligible(m: ModelConfig, t: TaskDefinition) -> bool:
        if t.min_context_window > m.capabilities.context_window:
            return False
        if t.input_images and not m.capabilities.vision:
            return False
        if t.tools_schema and not m.capabilities.tools:
            return False
        return True

    async def _run_model(cfg: ModelConfig) -> None:
        elig_tasks = [t for t in tasks if _eligible(cfg, t) and not _is_done(cfg.name, t.id)]
        if not elig_tasks:
            log(f"[{cfg.name}] All eligible tasks already completed.")
            return

        # OpenRouter Batch API rejects base64 data-URI images, so route vision tasks to sync on OpenRouter.
        # OpenAI Chat Completions Batch rejects default reasoning + tools on gpt-6-*, so route tool tasks to sync when use_max_completion_tokens.
        def _batch_eligible(t: TaskDefinition) -> bool:
            if t.multi_turn:
                return False
            if cfg.batch_api == "openrouter" and t.input_images:
                return False
            if cfg.batch_api == "openai" and cfg.defaults.use_max_completion_tokens and t.tools_schema:
                return False
            return True

        single_tasks = [t for t in elig_tasks if _batch_eligible(t)]
        sync_queue: list[TaskDefinition] = [t for t in elig_tasks if not _batch_eligible(t)]

        # 1. Batch path for eligible single-turn tasks when model has batch_api configured
        if cfg.batch_api in {"openai", "openrouter"} and single_tasks:
            prepared: dict[str, tuple[TaskDefinition, Path, str, dict[str, Any], list[dict[str, Any]], list[str]]] = {}
            for t in single_tasks:
                od = run_dir / cfg.name / t.id
                pt, pctx, msgs, cimgs = _prepare_single_turn_task(t, od, seed=seed)
                prepared[t.id] = (t, od, pt, pctx, msgs, cimgs)
            job_file = jobs_dir / f"{cfg.name}_{cfg.batch_api}.json"
            try:
                if cfg.batch_api == "openai":
                    batch_resps = await _run_openai_batch(cfg, prepared, job_file, log)
                else:
                    batch_resps = await _run_openrouter_batch(cfg, prepared, job_file, log)
            except Exception as exc:
                log(f"  [{cfg.name}] Batch API error ({exc!r}); falling back to async sync for {len(single_tasks)} single-turn tasks")
                batch_resps = None
                sync_queue = single_tasks + sync_queue

            if batch_resps is not None:
                for tid, (t, od, pt, pctx, _msgs, cimgs) in prepared.items():
                    resp = batch_resps.get(tid)
                    if resp is None or resp.error:
                        log(f"  [{cfg.name}] Batch item {tid} failed ({resp.error if resp else 'missing'}); queueing sync retry")
                        sync_queue.append(t)
                        continue
                    res = await _finalize_single_turn_result(
                        cfg, t, od, pt, pctx, cimgs, resp, enable_browser=enable_browser
                    )
                    sc = f"{res.final_score * 100:.0f}%" if res.final_score is not None else "pending-judge"
                    log(f"  [BATCH DONE] {cfg.name:18s} | {tid:28s} | score={sc} | tok={res.usage.completion_tokens}{' TRUNC' if res.truncated else ''}")
        else:
            sync_queue = elig_tasks

        # 2. Async sync path for multi-turn tasks, non-batch models, and any failed batch items
        if sync_queue:
            prov = build_provider(cfg)
            sem = asyncio.Semaphore(max(1, sync_concurrency))
            log(f"[{cfg.name}] Running {len(sync_queue)} task(s) via async sync (concurrency={sync_concurrency})...")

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

            await asyncio.gather(*(_one(t) for t in sync_queue))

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
