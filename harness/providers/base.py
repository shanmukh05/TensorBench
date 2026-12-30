"""Abstract base provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from harness.models_schema import ModelConfig, ModelResponse


class BaseProvider(ABC):
    """Base interface implemented by all model providers."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    @abstractmethod
    async def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> ModelResponse:
        """Send a chat completion request and return a normalized ModelResponse."""

    async def aclose(self) -> None:
        """Release reusable connections when the evaluation ends."""

    async def healthcheck(self) -> tuple[bool, str]:
        """Run a minimal ping prompt to verify endpoint connectivity and auth."""
        resp = await self.generate(
            [{"role": "user", "content": "Reply with exactly: OK"}],
            temperature=0.0,
            max_tokens=256,
        )
        if resp.error:
            return False, resp.error
        preview = (resp.content or resp.reasoning or "").strip().replace("\n", " ")[:80]
        return True, f"Connected ({resp.latency_seconds:.2f}s): {preview}"
