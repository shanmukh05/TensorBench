"""Model provider adapters (OpenAI-compatible, Anthropic, Gemini, and custom per-model adapters)."""

from __future__ import annotations

from harness.models_schema import ModelConfig
from harness.providers.anthropic_api import AnthropicProvider
from harness.providers.base import BaseProvider
from harness.providers.custom_loader import load_custom_provider
from harness.providers.gemini_api import GeminiProvider
from harness.providers.openai_compat import OpenAICompatProvider
from harness.providers.responses import ResponsesProvider

_FACTORIES = {
    "openai_compat": OpenAICompatProvider,
    "azure_openai": OpenAICompatProvider,
    "openai_responses": ResponsesProvider,
    "anthropic": AnthropicProvider,
    "gemini": GeminiProvider,
    "custom": load_custom_provider,
}


def build_provider(config: ModelConfig) -> BaseProvider:
    """Construct an adapter without making a request."""
    return _FACTORIES[config.provider](config)


__all__ = ["BaseProvider", "build_provider"]
