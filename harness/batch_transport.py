"""OpenAI and OpenRouter candidate batch transports."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from harness.models_schema import (
    ModelConfig,
    ModelResponse,
    TaskDefinition,
    TokenUsage,
    ToolCallRecord,
)
from harness.providers.openai_compat import _parse_json_args, _split_think_tags


def _build_chat_body(
    cfg: ModelConfig,
    task: TaskDefinition,
    messages: list[dict[str, Any]],
    *,
    for_batch: bool = True,
) -> dict[str, Any]:
    model_id = (cfg.batch_model or cfg.model) if for_batch else cfg.model
    eff_max = task.max_tokens or (
        (cfg.batch_max_tokens or cfg.defaults.max_tokens) if for_batch else cfg.defaults.max_tokens
    )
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
        raw_content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in raw_content)
    raw_reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if isinstance(raw_reasoning, list):
        raw_reasoning = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in raw_reasoning)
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
        cached_input_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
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
    headers = {"Authorization": f"Bearer {cfg.api_key}", **cfg.extra_headers}
    base_url = (cfg.base_url or "https://api.openai.com/v1").rstrip("/")
    job_state_file.parent.mkdir(parents=True, exist_ok=True)

    batch_id: str | None = None
    if job_state_file.is_file():
        saved = json.loads(job_state_file.read_text(encoding="utf-8"))
        if (saved.get("id") or saved.get("batch_id")) and saved.get("status") not in {
            "failed",
            "expired",
            "cancelled",
        }:
            batch_id = saved.get("id") or saved["batch_id"]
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
                log(
                    f"  [OpenRouter Batch] {cfg.name} {batch_id}: transient network error ({net_exc!r}), retrying..."
                )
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
                raise RuntimeError(
                    f"OpenAI batch {batch_id} ended with status={status}: {batch.get('errors')}"
                )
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
                    responses[tid] = _parse_chat_completion_body(
                        resp_wrap.get("body") or {}, latency=elapsed / max(1, len(prepared))
                    )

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
                        responses[tid] = ModelResponse(
                            error=str(obj.get("error") or obj.get("response") or "Batch item error")[:400]
                        )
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
        **cfg.extra_headers,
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
            cr = await client.post(
                f"{base_url}/batches", headers=headers, content=payload_str.encode("utf-8")
            )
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
                log(
                    f"  [OpenRouter Batch] {cfg.name} {batch_id}: transient network error ({net_exc!r}), retrying..."
                )
                await asyncio.sleep(poll_interval)
                continue
            if st.status_code in {404, 429, 500, 502, 503, 504}:
                log(
                    f"  [OpenRouter Batch] {cfg.name} {batch_id}: transient HTTP {st.status_code} (propagating), retrying..."
                )
                await asyncio.sleep(poll_interval)
                continue
            if st.status_code >= 400:
                raise RuntimeError(f"OpenRouter batch poll HTTP {st.status_code}: {st.text[:300]}")
            batch = st.json()
            job_state_file.write_text(json.dumps(batch, indent=2), encoding="utf-8")
            info = batch.get("data") if isinstance(batch.get("data"), dict) else batch
            status = str(info.get("status") or "").lower()
            done_n = info.get("completed_requests") or (info.get("request_counts") or {}).get("completed", 0)
            tot_n = info.get("total_requests") or (info.get("request_counts") or {}).get(
                "total", len(prepared)
            )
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
                responses[tid] = ModelResponse(
                    error=f"HTTP {resp_wrap.get('status_code')}: {str(body)[:300]}"
                )
            else:
                responses[tid] = _parse_chat_completion_body(
                    body or {}, latency=elapsed / max(1, len(prepared))
                )
        return responses
