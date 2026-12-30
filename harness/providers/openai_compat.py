"""OpenAI-compatible provider supporting streaming TTFT/TPS, reasoning_content, and tool calls."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any
from urllib.parse import urlsplit

import httpx
from openai import AsyncAzureOpenAI, AsyncOpenAI

from harness.evaluators.structured import parse_object
from harness.models_schema import ModelConfig, ModelResponse, TokenUsage, ToolCallRecord
from harness.providers.base import BaseProvider

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _split_think_tags(text: str, existing_reasoning: str = "") -> tuple[str, str]:
    """Separate inline `<think>...</think>` reasoning blocks from final content."""
    if not text:
        return "", existing_reasoning
    matches = THINK_RE.findall(text)
    if not matches:
        return text, existing_reasoning
    cleaned = THINK_RE.sub("", text).strip()
    extra = "\n\n".join(m.strip() for m in matches if m.strip())
    combined_reasoning = f"{existing_reasoning}\n\n{extra}".strip() if existing_reasoning else extra
    return cleaned, combined_reasoning


def _parse_json_args(raw: str) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        return parse_object(raw)
    except (ValueError, RecursionError):
        return {"_raw": raw}


class OpenAICompatProvider(BaseProvider):
    """Works with OpenAI, Sabi-Noema-1.5, vLLM, SGLang, OpenRouter, Ollama, DeepSeek, etc."""

    def __init__(self, config: ModelConfig, *, isolated: bool = False) -> None:
        super().__init__(config)
        base_url = config.base_url
        if base_url and not base_url.startswith(("http://", "https://")):
            base_url = f"https://{base_url}"

        common = dict(
            api_key=config.api_key or "EMPTY",
            default_headers=config.extra_headers or None,
            timeout=float(config.defaults.timeout_seconds),
            max_retries=2,
        )
        if isolated:
            if not base_url or urlsplit(base_url).hostname not in {"127.0.0.1", "::1"}:
                raise ValueError("Holdout inference requires a numeric loopback address")
            common["http_client"] = httpx.AsyncClient(trust_env=False, follow_redirects=False)
        if config.provider == "azure_openai":
            if not config.api_version or not base_url:
                raise ValueError("Azure requires base_url and api_version")
            self._client = AsyncAzureOpenAI(azure_endpoint=base_url, api_version=config.api_version, **common)
        else:
            self._client = AsyncOpenAI(base_url=base_url, **common)

    async def aclose(self) -> None:
        await self._client.close()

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
        eff_temp = self.config.defaults.temperature if temperature is None else temperature
        eff_max_tokens = self.config.defaults.max_tokens if max_tokens is None else max_tokens

        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.config.defaults.use_max_completion_tokens:
            kwargs["max_completion_tokens"] = eff_max_tokens
        else:
            kwargs["max_tokens"] = eff_max_tokens
        if eff_temp is not None:
            kwargs["temperature"] = eff_temp
        if self.config.defaults.top_p is not None:
            kwargs["top_p"] = self.config.defaults.top_p
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
            # OpenAI GPT-6 Chat Completions requires reasoning_effort="none" when passing function tools.
            if self.config.defaults.use_max_completion_tokens and "reasoning_effort" not in kwargs:
                kwargs["reasoning_effort"] = "none"

        extra_body = dict(self.config.defaults.extra_body)
        if extra_params:
            extra_body.update(extra_params)
        if extra_body:
            kwargs["extra_body"] = extra_body

        wall_timeout = float(self.config.defaults.timeout_seconds)
        if not self.config.defaults.stream:
            kwargs.pop("stream")
            kwargs.pop("stream_options")
            try:
                return await asyncio.wait_for(self._generate_non_stream(kwargs, t0), timeout=wall_timeout)
            except Exception as exc:
                return ModelResponse(
                    error=f"Chat request failed: {type(exc).__name__}",
                    latency_seconds=time.perf_counter() - t0,
                )
        try:
            return await asyncio.wait_for(self._generate_stream(kwargs, t0), timeout=wall_timeout)
        except asyncio.TimeoutError:
            return ModelResponse(
                error=f"OpenAI-compat streaming request timed out after {wall_timeout:.0f}s",
                latency_seconds=time.perf_counter() - t0,
            )
        except Exception as stream_exc:
            # Only fall back to non-streaming when the gateway rejects streaming/stream_options
            # (e.g. HTTP 400); do not hang retrying non-stream after a mid-stream network/timeout drop.
            msg_l = str(stream_exc).lower()
            is_stream_unsupported = any(
                k in msg_l for k in ("stream_options", "stream", "unsupported", "400")
            )
            if not is_stream_unsupported:
                return ModelResponse(
                    error=f"OpenAI-compat stream error: {stream_exc!r}",
                    latency_seconds=time.perf_counter() - t0,
                )
            kwargs.pop("stream", None)
            kwargs.pop("stream_options", None)
            try:
                return await asyncio.wait_for(self._generate_non_stream(kwargs, t0), timeout=wall_timeout)
            except asyncio.TimeoutError:
                return ModelResponse(
                    error=f"OpenAI-compat non-stream request timed out after {wall_timeout:.0f}s (stream error: {stream_exc})",
                    latency_seconds=time.perf_counter() - t0,
                )
            except Exception as exc:
                return ModelResponse(
                    error=f"OpenAI-compat request failed: {exc} (stream error: {stream_exc})",
                    latency_seconds=time.perf_counter() - t0,
                )

    async def _generate_stream(self, kwargs: dict[str, Any], t0: float) -> ModelResponse:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_accum: dict[int, dict[str, str]] = {}
        finish_reason = "stop"
        ttft: float | None = None
        first_answer = None
        usage = TokenUsage()

        stream = await self._client.chat.completions.create(**kwargs)
        async for chunk in stream:
            if getattr(chunk, "usage", None):
                u = chunk.usage
                details = getattr(u, "completion_tokens_details", None)
                r_toks = getattr(details, "reasoning_tokens", 0) if details else 0
                usage = TokenUsage(
                    peak_memory_gib=getattr(u, "peak_memory_gib", None),
                    energy_wh=getattr(u, "energy_wh", None),
                    cached_input_tokens=getattr(
                        getattr(u, "prompt_tokens_details", None), "cached_tokens", None
                    ),
                    prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(u, "completion_tokens", 0) or 0,
                    reasoning_tokens=r_toks or 0,
                    total_tokens=getattr(u, "total_tokens", 0) or 0,
                )

            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                finish_reason = choice.finish_reason
            delta = choice.delta
            if delta is None:
                continue

            # Reasoning field used by vLLM/SGLang qwen3 parser, DeepSeek, OpenRouter
            r_chunk = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if r_chunk:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                reasoning_parts.append(r_chunk)

            if delta.content:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                if first_answer is None and delta.content.strip():
                    first_answer = time.perf_counter() - t0
                content_parts.append(delta.content)

            if delta.tool_calls:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                for tc in delta.tool_calls:
                    idx = tc.index if tc.index is not None else 0
                    slot = tool_accum.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            slot["name"] += tc.function.name
                        if tc.function.arguments:
                            slot["arguments"] += tc.function.arguments

        elapsed = time.perf_counter() - t0
        raw_content = "".join(content_parts)
        raw_reasoning = "".join(reasoning_parts)
        content, reasoning = _split_think_tags(raw_content, raw_reasoning)

        tool_calls = [
            ToolCallRecord(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                arguments=_parse_json_args(slot["arguments"]),
                raw_arguments=slot["arguments"],
            )
            for idx, slot in sorted(tool_accum.items())
            if slot["name"]
        ]

        tps = None
        decode_time = max(elapsed, 0.001)
        if usage.completion_tokens > 0:
            tps = round(usage.completion_tokens / decode_time, 2)

        return ModelResponse(
            content=content,
            reasoning=reasoning,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            latency_seconds=round(elapsed, 3),
            first_answer_seconds=first_answer if "<think>" not in raw_content else None,
            ttft_seconds=round(ttft, 3) if ttft is not None else None,
            tokens_per_second=tps,
        )

    async def _generate_non_stream(self, kwargs: dict[str, Any], t0: float) -> ModelResponse:
        resp = await self._client.chat.completions.create(**kwargs)
        elapsed = time.perf_counter() - t0
        choice = resp.choices[0]
        msg = choice.message

        raw_reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
        content, reasoning = _split_think_tags(msg.content or "", raw_reasoning)

        tool_calls: list[ToolCallRecord] = []
        if msg.tool_calls:
            for idx, tc in enumerate(msg.tool_calls):
                raw_args = tc.function.arguments or ""
                tool_calls.append(
                    ToolCallRecord(
                        id=tc.id or f"call_{idx}",
                        name=tc.function.name,
                        arguments=_parse_json_args(raw_args),
                        raw_arguments=raw_args,
                    )
                )

        usage = TokenUsage()
        if resp.usage:
            details = getattr(resp.usage, "completion_tokens_details", None)
            r_toks = getattr(details, "reasoning_tokens", 0) if details else 0
            usage = TokenUsage(
                peak_memory_gib=getattr(resp.usage, "peak_memory_gib", None),
                energy_wh=getattr(resp.usage, "energy_wh", None),
                cached_input_tokens=getattr(resp.usage.prompt_tokens_details, "cached_tokens", None),
                prompt_tokens=resp.usage.prompt_tokens or 0,
                completion_tokens=resp.usage.completion_tokens or 0,
                reasoning_tokens=r_toks or 0,
                total_tokens=resp.usage.total_tokens or 0,
            )

        tps = round(usage.completion_tokens / max(elapsed, 0.001), 2) if usage.completion_tokens else None
        return ModelResponse(
            content=content,
            reasoning=reasoning,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason or "stop",
            usage=usage,
            latency_seconds=round(elapsed, 3),
            ttft_seconds=None,
            tokens_per_second=tps,
        )
