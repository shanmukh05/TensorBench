"""Google Gemini REST API provider with full multimodal (vision) + tool-calling support."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from harness.models_schema import ModelConfig, ModelResponse, TokenUsage, ToolCallRecord
from harness.providers.base import BaseProvider

DATA_URI_RE = re.compile(r"^data:([^;]+);base64,(.+)$", re.DOTALL)


def _content_to_gemini_parts(content: Any) -> list[dict[str, Any]]:
    """Convert OpenAI-style string or multimodal content list into Gemini `parts`."""
    if isinstance(content, str):
        return [{"text": content}]
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        for item in content:
            if not isinstance(item, dict):
                parts.append({"text": str(item)})
                continue
            itype = item.get("type")
            if itype == "text":
                parts.append({"text": str(item.get("text", ""))})
            elif itype == "image_url":
                url = str((item.get("image_url") or {}).get("url", ""))
                m = DATA_URI_RE.match(url)
                if m:
                    parts.append({"inlineData": {"mimeType": m.group(1), "data": m.group(2)}})
        return parts or [{"text": ""}]
    return [{"text": str(content)}]


class GeminiProvider(BaseProvider):
    """Native Gemini generateContent REST adapter supporting text, vision, and function calling."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.base_url = (
            config.base_url or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")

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
        contents: list[dict[str, Any]] = []

        for m in messages:
            role = m.get("role")
            if role == "system":
                system_parts.append(str(m.get("content", "")))
            elif role == "assistant":
                parts: list[dict[str, Any]] = []
                if m.get("content"):
                    parts.extend(_content_to_gemini_parts(m["content"]))
                for tc in m.get("tool_calls", []):
                    fn = tc.get("function", tc)
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    parts.append({"functionCall": {"name": fn["name"], "args": args}})
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            elif role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": m.get("name", "tool"),
                                    "response": {"result": m.get("content", "")},
                                }
                            }
                        ],
                    }
                )
            else:
                contents.append({"role": "user", "parts": _content_to_gemini_parts(m.get("content", ""))})

        gen_cfg: dict[str, Any] = {
            "maxOutputTokens": max_tokens or self.config.defaults.max_tokens,
        }
        eff_temp = self.config.defaults.temperature if temperature is None else temperature
        if eff_temp is not None:
            gen_cfg["temperature"] = eff_temp
        if self.config.defaults.top_p is not None:
            gen_cfg["topP"] = self.config.defaults.top_p

        payload: dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            decls = []
            for t in tools:
                fn = t.get("function", t)
                decls.append(
                    {
                        "name": fn["name"],
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            payload["tools"] = [{"functionDeclarations": decls}]
        if self.config.defaults.extra_body:
            payload.update(self.config.defaults.extra_body)
        if extra_params:
            for k, v in extra_params.items():
                if k == "generationConfig" and isinstance(v, dict):
                    gen_cfg.update(v)
                elif k in {"responseMimeType", "responseSchema", "thinkingConfig", "topK", "stopSequences"}:
                    gen_cfg[k] = v
                else:
                    payload[k] = v

        url = f"{self.base_url}/models/{self.config.model}:generateContent"
        headers = {
            "x-goog-api-key": self.config.api_key or "",
            "content-type": "application/json",
            **self.config.extra_headers,
        }

        try:
            async with httpx.AsyncClient(timeout=float(self.config.defaults.timeout_seconds)) as client:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code >= 400:
                    return ModelResponse(
                        error=f"Gemini API HTTP {resp.status_code}: {resp.text[:400]}",
                        latency_seconds=round(time.perf_counter() - t0, 3),
                    )
                data = resp.json()
        except Exception as exc:
            return ModelResponse(
                error=f"Gemini API error: {exc}",
                latency_seconds=round(time.perf_counter() - t0, 3),
            )

        elapsed = time.perf_counter() - t0
        texts: list[str] = []
        thoughts: list[str] = []
        tool_calls: list[ToolCallRecord] = []

        cand = (data.get("candidates") or [{}])[0]
        for idx, part in enumerate(cand.get("content", {}).get("parts", [])):
            if part.get("thought") and part.get("text"):
                thoughts.append(part["text"])
            elif "text" in part:
                texts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(
                    ToolCallRecord(
                        id=f"call_{idx}",
                        name=fc.get("name", ""),
                        arguments=fc.get("args", {}),
                    )
                )

        um = data.get("usageMetadata", {})
        usage = TokenUsage(
            prompt_tokens=um.get("promptTokenCount", 0),
            completion_tokens=um.get("candidatesTokenCount", 0) + um.get("thoughtsTokenCount", 0),
            cached_input_tokens=um.get("cachedContentTokenCount"),
            reasoning_tokens=um.get("thoughtsTokenCount", 0),
            total_tokens=um.get("totalTokenCount", 0),
        )
        tps = round(usage.completion_tokens / max(elapsed, 0.001), 2) if usage.completion_tokens else None
        raw_finish = str(cand.get("finishReason", "STOP")).lower()
        finish = "length" if "max_tokens" in raw_finish else raw_finish

        return ModelResponse(
            content="\n".join(texts).strip(),
            reasoning="\n\n".join(thoughts).strip(),
            tool_calls=tool_calls,
            finish_reason=finish,
            usage=usage,
            latency_seconds=round(elapsed, 3),
            ttft_seconds=None,
            tokens_per_second=tps,
            raw_response=data,
        )
