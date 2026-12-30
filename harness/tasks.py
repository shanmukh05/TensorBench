"""Materialize a task once per trial, with the same input contract in every runner."""

import base64
import hashlib
import inspect
import json
import shutil
from pathlib import Path
from typing import Any

from harness.evaluators.deterministic import load_task_module
from harness.models_schema import ModelConfig, TaskDefinition


def task_fingerprint(task: TaskDefinition) -> str:
    # Inventory labels can change without affecting benchmark comparability.
    config = task.model_dump(exclude={"tags", "inspiration", "description", "title", "challenge_of"})
    if task.score_policy == "default":
        config.pop("score_policy")
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    if task.task_dir:
        for name in ["verify.py", *task.input_images]:
            path = task.task_dir / name
            if path.is_file():
                digest.update(path.read_bytes())
    return digest.hexdigest()


def _build_initial_user_content(
    task: TaskDefinition, prompt_text: str, output_dir: Path
) -> tuple[Any, list[str]]:
    """Build plain string or multimodal list if task includes `input_images`."""
    copied_names: list[str] = []
    if not task.input_images or not task.task_dir:
        return prompt_text, copied_names

    blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for rel in task.input_images:
        src = task.task_dir / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing task image: {src}")
        dst = output_dir / f"input_{src.name}"
        shutil.copy2(src, dst)
        copied_names.append(dst.name)
        b64 = base64.b64encode(src.read_bytes()).decode("ascii")
        mime = "image/jpeg" if src.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    return blocks, copied_names


def incompatibility(model: ModelConfig, task: TaskDefinition) -> str | None:
    if task.min_context_window > model.capabilities.context_window:
        return f"Requires a context window of at least {task.min_context_window} tokens"
    if task.input_images and not model.capabilities.vision:
        return "Requires vision inputs"
    if task.tools_schema and not model.capabilities.tools:
        return "Requires tool calls"
    return None


def prompt_for(task: TaskDefinition, module: Any, seed: int) -> tuple[str, dict]:
    if not task.prompt_generator:
        return task.prompt, {}
    generator = getattr(module, task.prompt_generator)
    generated = generator(seed=seed) if "seed" in inspect.signature(generator).parameters else generator()
    prompt, context = generated if isinstance(generated, tuple) else (generated, {})
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(context, dict):
        raise ValueError(f"{task.id} must return a prompt or (prompt, context)")
    return prompt, context


def prepare_task(task: TaskDefinition, output_dir: Path, seed: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    module = load_task_module(task)
    prompt, context = prompt_for(task, module, seed)
    content, images = _build_initial_user_content(task, prompt, output_dir)
    messages = []
    if task.system_prompt:
        messages.append({"role": "system", "content": task.system_prompt})
    messages.append({"role": "user", "content": content})
    return module, prompt, context, messages, images


def model_fingerprint(model: ModelConfig) -> str:
    # Only the digest is persisted. Credentials are excluded from model_dump.
    data = model.model_dump(exclude={"aliases", "display_name", "notes", "api_key_env"})
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode())
    if model.provider == "custom" and model.config_dir:
        digest.update((model.config_dir / "adapter.py").read_bytes())
    return digest.hexdigest()
