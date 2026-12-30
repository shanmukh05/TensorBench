"""Anthropic Messages API provider with multimodal (vision) + tool-calling support."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from harness.models_schema import ModelConfig, ModelResponse, TokenUsage, ToolCallRecord
from harness.providers.base import BaseProvider

DATA_URI_RE = re.compile(r"^data:([^;]+);base64,(.+)$", re.DOTALL)


def _content_to_anthropic(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for item in content:
            if not isinstance(item, dict):
                blocks.append({"type": "text", "text": str(item)})
                continue
            itype = item.get("type")
            if itype == "text":
                blocks.append({"type": "text", "text": str(item.get("text", ""))})
            elif itype == "image_url":
                url = str((item.get("image_url") or {}).get("url", ""))
                m = DATA_URI_RE.match(url)
                if m:
                    blocks.append(
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": m.group(1), "data": m.group(2)},
                        }
                    )
        return blocks or ""
    return str(content)


def _convert_openai_tools_to_anthropic(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted = []
    for t in tools:
        fn = t.get("function", t)
        converted.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return converted


class AnthropicProvider(BaseProvider):
    """Native Anthropic Messages API adapter via httpx."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.base_url = (config.base_url or "https://api.anthropic.com").rstrip("/")

    async def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> ModelResponse:
        t0 = time.perf_counter()
        system_parts: list[str] = []
        anth_msgs: list[dict[str, Any]] = []

        for m in messages:
            role = m.get("role")
            if role == "system":
                system_parts.append(str(m.get("content", "")))
            elif role == "tool":
                anth_msgs.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m.get("tool_call_id", "call_0"),
                                "content": str(m.get("content", "")),
                            }
                        ],
                    }
                )
            elif role == "assistant" and m.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": str(m["content"])})
                for tc in m["tool_calls"]:
                    fn = tc.get("function", tc)
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.get("id", "call_0"),
                            "name": fn["name"],
                            "input": args,
                        }
                    )
                anth_msgs.append({"role": "assistant", "content": blocks})
            else:
                anth_msgs.append({"role": role, "content": _content_to_anthropic(m.get("content", ""))})

        payload: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens or self.config.defaults.max_tokens,
            "messages": anth_msgs,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        eff_temp = self.config.defaults.temperature if temperature is None else temperature
        if eff_temp is not None:
            payload["temperature"] = eff_temp
        if tools:
            payload["tools"] = _convert_openai_tools_to_anthropic(tools)
        if self.config.defaults.extra_body:
            payload.update(self.config.defaults.extra_body)
        if extra_params:
            payload.update(extra_params)

        headers = {
            "x-api-key": self.config.api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            **self.config.extra_headers,
        }

        try:
            async with httpx.AsyncClient(timeout=float(self.config.defaults.timeout_seconds)) as client:
                resp = await client.post(f"{self.base_url}/v1/messages", json=payload, headers=headers)
                if resp.status_code >= 400:
                    return ModelResponse(
                        error=f"Anthropic HTTP {resp.status_code}: {resp.text[:400]}",
                        latency_seconds=round(time.perf_counter() - t0, 3),
                    )
                data = resp.json()
        except Exception as exc:
            return ModelResponse(error=f"Anthropic API error: {exc}", latency_seconds=round(time.perf_counter() - t0, 3))

        elapsed = time.perf_counter() - t0
        texts: list[str] = []
        thinking: list[str] = []
        tool_calls: list[ToolCallRecord] = []

        for block in data.get("content", []):
            btype = block.get("type")
            if btype == "text":
                texts.append(block.get("text", ""))
            elif btype == "thinking":
                thinking.append(block.get("thinking", ""))
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCallRecord(
                        id=block.get("id", ""),
                        name=block.get("name", ""),
                        arguments=block.get("input", {}),
                    )
                )

        u = data.get("usage", {})
        inputs = sum(u.get(key, 0) for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        usage = TokenUsage(
            cached_input_tokens=u.get("cache_read_input_tokens"),
            prompt_tokens=inputs,
            completion_tokens=u.get("output_tokens", 0),
            total_tokens=inputs + u.get("output_tokens", 0),
        )
        tps = round(usage.completion_tokens / max(elapsed, 0.001), 2) if usage.completion_tokens else None
        stop_r = data.get("stop_reason", "end_turn")
        finish = "length" if stop_r == "max_tokens" else stop_r

        return ModelResponse(
            content="\n".join(texts).strip(),
            reasoning="\n\n".join(thinking).strip(),
            tool_calls=tool_calls,
            finish_reason=finish,
            usage=usage,
            latency_seconds=round(elapsed, 3),
            ttft_seconds=None,
            tokens_per_second=tps,
            raw_response=data,
        )
