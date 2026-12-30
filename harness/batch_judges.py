"""Batch grading for Gemini and OpenRouter."""

from __future__ import annotations

import asyncio
import json
from contextlib import aclosing
from pathlib import Path
from typing import Any, Callable

import httpx

from harness.batch_state import signature
from harness.batch_transport import _parse_chat_completion_body
from harness.evaluators.judge import (
    JUDGE_SYSTEM_PROMPT,
    _encode_image_data_uri,
    _extract_json_obj,
    _score,
    evaluate_with_llm_judge,
    should_judge_task,
)
from harness.evaluators.scoring import compute_final_score as _compute_final_score
from harness.models_schema import (
    JudgeCriterionScore,
    JudgeResult,
    ModelConfig,
    ModelResponse,
    RunManifest,
    TaskDefinition,
    TaskRunResult,
)
from harness.providers import build_provider
from harness.providers.gemini_api import _content_to_gemini_parts
from harness.tasks import model_fingerprint


def _build_gemini_judge_request(
    task: TaskDefinition,
    res: TaskRunResult,
    output_dir: Path,
    judge_cfg: ModelConfig,
) -> dict[str, Any]:
    """Build one Gemini `GenerateContentRequest` identical to `evaluate_with_llm_judge`."""
    rubric_lines = (
        "\n".join(f"- {r}" for r in task.rubric) or "- Overall task completion, accuracy, and craft"
    )
    artifact_preview = res.extracted_artifact or res.raw_content
    if len(artifact_preview) > 14000:
        artifact_preview = (
            artifact_preview[:9000]
            + f"\n\n... [TRUNCATED {len(artifact_preview) - 13000} CHARS] ...\n\n"
            + artifact_preview[-4000:]
        )
    prompt_preview = (
        res.prompt_used if len(res.prompt_used) <= 4000 else (res.prompt_used[:3000] + "\n...[truncated]...")
    )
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
    cand = (resp_obj.get("candidates") or [{}])[0] or {}
    parts = (cand.get("content") or {}).get("parts") or []
    text_parts = [
        p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought")
    ]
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
            if (
                not br
                or not br.rendered
                or not br.screenshot_path
                or not (rf.parent / br.screenshot_path).is_file()
            ):
                continue
        key = f"{res.model_name}__{res.task_id}"
        req_obj = _build_gemini_judge_request(task, res, rf.parent, judge_cfg)
        vis_flag = any(isinstance(p, dict) and "inlineData" in p for p in req_obj["contents"][0]["parts"])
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

    log(
        f"[Gemini Batch Judge] Submitting {len(items)} judge request(s) in {len(chunks)} chunk(s) to {judge_cfg.batch_model or judge_cfg.model}"
    )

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

    async with aclosing(judge_prov), httpx.AsyncClient(timeout=180.0) as client:
        op_chunks: list[tuple[str, list[Any], Path]] = []
        for idx, ch in enumerate(chunks, start=1):
            ch_sig = signature([model_fingerprint(judge_cfg), [(it[0], it[5]) for it in ch]])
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
                                "requests": [{"request": it[5], "metadata": {"key": it[0]}} for it in ch]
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
                log(
                    f"  [Gemini Batch Judge] Submitted chunk {idx}/{len(chunks)} ({len(ch)} tasks): {op_name}"
                )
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
                log(
                    f"  [Gemini Batch Judge] Chunk {idx}/{len(op_chunks)} ({op_name}): done={op.get('done')} state={st}"
                )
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
    rubric_lines = (
        "\n".join(f"- {r}" for r in task.rubric) or "- Overall task completion, accuracy, and craft"
    )
    artifact_preview = res.extracted_artifact or res.raw_content
    if len(artifact_preview) > 14000:
        artifact_preview = (
            artifact_preview[:9000]
            + f"\n\n... [TRUNCATED {len(artifact_preview) - 13000} CHARS] ...\n\n"
            + artifact_preview[-4000:]
        )
    prompt_preview = (
        res.prompt_used if len(res.prompt_used) <= 4000 else (res.prompt_used[:3000] + "\n...[truncated]...")
    )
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
                    attached_images.insert(
                        0, (f"Reference input image ({rel})", _encode_image_data_uri(ref_p))
                    )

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
            log(
                f"[OpenRouter Batch Judge] Staging {count} screenshot(s) to https://huggingface.co/datasets/{repo_id} (index.json untouched)..."
            )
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
            if (
                not br
                or not br.rendered
                or not br.screenshot_path
                or not (rf.parent / br.screenshot_path).is_file()
            ):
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

    async with aclosing(judge_prov), httpx.AsyncClient(timeout=180.0) as client:
        for m_name, group in by_model.items():
            digest = signature([model_fingerprint(judge_cfg), [(it[0], it[5]) for it in group]])
            state_file = jobs_dir / f"or_judge_{m_name}_{digest}.json"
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
                cr = await client.post(
                    f"{base_url}/batches", headers=headers, content=payload_str.encode("utf-8")
                )
                if cr.status_code >= 400:
                    log(
                        f"  [OpenRouter Batch Judge] Create failed for {m_name} (HTTP {cr.status_code}: {cr.text[:220]}); falling back to sync judge"
                    )
                    for _key, rf, task, res, _vf, _msgs in group:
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
                    log(
                        f"  [OpenRouter Batch Judge] {m_name} {batch_id}: transient network error ({net_exc!r}), retrying..."
                    )
                    await asyncio.sleep(poll_interval)
                    continue
                if st.status_code in {404, 429, 500, 502, 503, 504}:
                    log(
                        f"  [OpenRouter Batch Judge] {m_name} {batch_id}: transient HTTP {st.status_code}, retrying..."
                    )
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
                rr = await client.get(
                    f"{base_url}/batches/{batch_id}/results", headers=headers, params=params
                )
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
                            judge_model=judge_cfg.name,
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
                            judge_model=judge_cfg.name,
                            overall_score=0.0,
                            normalized_score=0.0,
                            visually_judged=vis_flag,
                            error=f"Judge JSON parse error: {exc} | raw={mr.content[:200]}",
                        )
                else:
                    jr = JudgeResult(
                        judge_model=judge_cfg.name,
                        overall_score=0.0,
                        normalized_score=0.0,
                        visually_judged=vis_flag,
                        error=(mr.error if mr else "Missing batch result"),
                    )

                if jr.error:
                    log(f"  [OpenRouter Judge Retry] {key}: {jr.error[:120]}")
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
    if judge_cfg.batch_api not in {"gemini", "openrouter"}:
        raise ValueError("Use judge for non-batch models or panels")
    manifest = run_dir / "manifest.json"
    if manifest.exists() and RunManifest.model_validate_json(manifest.read_text()).trials > 1:
        raise ValueError("Use judge to grade all trials of a multi-trial run")
    if judge_cfg.batch_api == "openrouter":
        return await run_openrouter_batch_judge(
            run_dir,
            judge_cfg,
            tasks_by_id,
            judge_mode=judge_mode,
            only_unjudged=only_unjudged,
            models_filter=models_filter,
            hf_image_repo=hf_image_repo,
            log=log,
            poll_interval=poll_interval,
        )
    return await run_gemini_batch_judge(
        run_dir,
        judge_cfg,
        tasks_by_id,
        judge_mode=judge_mode,
        only_unjudged=only_unjudged,
        models_filter=models_filter,
        log=log,
        poll_interval=poll_interval,
    )
