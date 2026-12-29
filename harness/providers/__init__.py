"""Model provider adapters (OpenAI-compatible, Anthropic, Gemini, and custom per-model adapters)."""

from __future__ import annotations

from harness.models_schema import ModelConfig
from harness.providers.anthropic_api import AnthropicProvider
from harness.providers.base import BaseProvider
from harness.providers.custom_loader import load_custom_provider
from harness.providers.gemini_api import GeminiProvider
from harness.providers.openai_compat import OpenAICompatProvider


def build_provider(config: ModelConfig) -> BaseProvider:
    """Instantiate the right provider for a ModelConfig."""
    # If the model directory has a custom `adapter.py`, prefer it when provider == "custom"
    if config.provider == "custom":
        return load_custom_provider(config)
    if config.provider == "openai_compat":
        return OpenAICompatProvider(config)
    if config.provider == "anthropic":
        return AnthropicProvider(config)
    if config.provider == "gemini":
        return GeminiProvider(config)
    raise ValueError(f"Unsupported provider type: {config.provider}")


__all__ = ["BaseProvider", "build_provider"]
