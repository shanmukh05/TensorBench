"""Endpoint presets are transport defaults, never claims about a particular model."""

from urllib.parse import urlsplit

import yaml
from pydantic import TypeAdapter

from harness.models_schema import Identifier, ModelConfig
from harness.registry import ROOT_DIR, discover_models

# provider, base URL, credential environment variable
PRESETS = {
    "openai": ("openai_compat", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "responses": ("openai_responses", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "azure": ("azure_openai", None, "AZURE_OPENAI_API_KEY"),
    "anthropic": ("anthropic", "https://api.anthropic.com", "ANTHROPIC_API_KEY"),
    "gemini": ("gemini", "https://generativelanguage.googleapis.com/v1beta", "GEMINI_API_KEY"),
    "openrouter": ("openai_compat", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": ("openai_compat", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "together": ("openai_compat", "https://api.together.ai/v1", "TOGETHER_API_KEY"),
    "deepseek": ("openai_compat", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "mistral": ("openai_compat", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "ollama": ("openai_compat", "http://localhost:11434/v1", None),
    "vllm": ("openai_compat", "http://localhost:8000/v1", None),
    "lmstudio": ("openai_compat", "http://localhost:1234/v1", None),
    "compatible": ("openai_compat", None, None),
}


def add_model(
    name: str,
    model: str,
    endpoint: str,
    base_url: str | None,
    api_version: str | None,
    key_env: str | None,
    vision: bool,
    tools: bool,
):
    if endpoint not in PRESETS:
        raise ValueError(f"Select one of {', '.join(PRESETS)}")
    provider, url, key = PRESETS[endpoint]
    if base_url and base_url.rstrip("/") != (url or "").rstrip("/") and url and key:
        raise ValueError("Use compatible and an explicit key variable for a custom gateway")
    if not (base_url or url) or (endpoint == "azure" and not api_version):
        raise ValueError("Supply --base-url and, for Azure, --api-version")
    parsed = urlsplit(base_url or url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Use an HTTP(S) base URL without credentials, query parameters or fragments")
    if name.lower() == "all" or name.lower() in {n.lower() for n in discover_models()}:
        raise ValueError(f"Model already exists: {name}")
    target = ROOT_DIR / "models" / TypeAdapter(Identifier).validate_python(name)
    config = ModelConfig(
        name=name,
        model=model,
        provider=provider,
        base_url=base_url or url,
        api_key_env=key_env or key,
        api_version=api_version,
        profile={"runtime":endpoint},
        capabilities={"vision": vision, "tools": tools},
        defaults={"temperature": None, "stream": endpoint not in {"ollama", "lmstudio"}},
    )
    target.mkdir(parents=True, exist_ok=False)
    file = target / "config.yaml"
    data = config.model_dump(exclude_unset=True)
    file.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return file
