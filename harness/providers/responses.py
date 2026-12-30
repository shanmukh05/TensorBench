"""Stateless OpenAI Responses adapter. Each request carries its own tool history."""

import asyncio
import time
from typing import Any

from harness.models_schema import ModelResponse, TokenUsage, ToolCallRecord
from harness.providers.openai_compat import OpenAICompatProvider, _parse_json_args


def _items(messages: list[dict]) -> list[dict]:
    items = []
    for msg in messages:
        role, content = msg["role"], msg.get("content")
        if role == "tool":
            items.append({"type": "function_call_output", "call_id": msg["tool_call_id"], "output": content})
            continue
        if isinstance(content, list):
            content = [
                {"type": "input_image", "image_url": part["image_url"]["url"]}
                if part["type"] == "image_url"
                else {"type": "input_text", "text": part["text"]}
                for part in content
            ]
        if content:
            items.append({"role": role, "content": content})
        for call in msg.get("tool_calls", []):
            items.append({"type": "function_call", "call_id": call["id"], **call["function"]})
    return items


class ResponsesProvider(OpenAICompatProvider):
    async def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        tools=None,
        temperature=None,
        max_tokens=None,
        extra_params=None,
    ) -> ModelResponse:
        start = time.perf_counter()
        defaults = self.config.defaults
        kwargs = {
            "model": self.config.model,
            "input": _items(messages),
            "store": False,
            "max_output_tokens": max_tokens or defaults.max_tokens,
            "extra_body": {**defaults.extra_body, **(extra_params or {})},
        }
        temp = defaults.temperature if temperature is None else temperature
        if temp is not None:
            kwargs["temperature"] = temp
        if defaults.top_p is not None:
            kwargs["top_p"] = defaults.top_p
        if tools:
            kwargs["tools"] = [{"type": "function", "strict": False, **tool["function"]} for tool in tools]
        try:
            async with asyncio.timeout(defaults.timeout_seconds):
                result = await self._client.responses.create(**kwargs)
            elapsed = time.perf_counter() - start
            if result.status not in ("completed", "incomplete"):
                return ModelResponse(error=f"Responses status: {result.status}", latency_seconds=elapsed)
            calls = [
                ToolCallRecord(
                    id=item.call_id,
                    name=item.name,
                    raw_arguments=item.arguments,
                    arguments=_parse_json_args(item.arguments),
                )
                for item in result.output
                if item.type == "function_call"
            ]
            usage = result.usage
            tokens = TokenUsage()
            if usage:
                tokens = TokenUsage(
                    prompt_tokens=usage.input_tokens,
                    cached_input_tokens=getattr(usage.input_tokens_details, "cached_tokens", None),
                    completion_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                    reasoning_tokens=getattr(usage.output_tokens_details, "reasoning_tokens", 0) or 0,
                )
            finish = "tool_calls" if calls else "stop"
            if result.status == "incomplete":
                if getattr(result.incomplete_details, "reason", None) != "max_output_tokens":
                    return ModelResponse(error="Incomplete response", latency_seconds=elapsed, usage=tokens)
                finish = "length"
            return ModelResponse(
                content=result.output_text,
                tool_calls=calls,
                usage=tokens,
                finish_reason=finish,
                latency_seconds=elapsed,
            )
        except Exception as exc:
            return ModelResponse(
                error=f"Responses request failed: {type(exc).__name__}",
                latency_seconds=time.perf_counter() - start,
            )
