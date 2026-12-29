"""Example custom model adapter.

Rename this file to `adapter.py` inside `models/<YourModelName>/` and set
`provider: custom` in `config.yaml` when a model uses a non-standard API,
authentication scheme, or local runtime.
"""

from __future__ import annotations

import time
from typing import Any

from harness.models_schema import ModelConfig, ModelResponse, TokenUsage
from harness.providers.base import BaseProvider


class CustomProvider(BaseProvider):
    """Minimal template for a custom endpoint."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)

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
        # Replace this with your custom HTTP / SDK / CLI invocation.
        content = f"Echo from custom adapter ({self.config.name}): {messages[-1].get('content', '')[:80]}"
        elapsed = time.perf_counter() - t0
        return ModelResponse(
            content=content,
            reasoning="",
            tool_calls=[],
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            latency_seconds=elapsed,
            ttft_seconds=elapsed,
            raw_response={"custom": True},
        )
