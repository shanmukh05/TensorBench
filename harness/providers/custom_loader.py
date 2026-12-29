"""Dynamic loader for model-specific `models/<ModelName>/adapter.py`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from harness.models_schema import ModelConfig
from harness.providers.base import BaseProvider


def load_custom_provider(config: ModelConfig) -> BaseProvider:
    if not config.config_dir:
        raise ValueError(f"Custom provider for {config.name} requires config_dir.")
    adapter_path: Path = config.config_dir / "adapter.py"
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Model '{config.name}' has provider='custom' but {adapter_path} does not exist."
        )

    spec = importlib.util.spec_from_file_location(f"custom_adapter_{config.name}", adapter_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load custom adapter from {adapter_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if hasattr(module, "CustomProvider"):
        return module.CustomProvider(config)
    if hasattr(module, "create_provider"):
        return module.create_provider(config)
    raise AttributeError(
        f"{adapter_path} must define a `CustomProvider(BaseProvider)` class or `create_provider(config)` function."
    )
