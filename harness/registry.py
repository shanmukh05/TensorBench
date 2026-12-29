"""Discovery and loading for Models (`models/*`) and TestSuites (`suites/*/*`)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

from harness.models_schema import ModelConfig, TaskDefinition

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
SUITES_DIR = ROOT_DIR / "suites"
RUNS_DIR = ROOT_DIR / "runs"

SUITE_METADATA: dict[str, dict[str, str]] = {
    "creative_image": {
        "title": "Creative: Code-to-Image",
        "icon": "palette",
        "description": "BrushArena-style p5.js painting, SVG spatial composition, and GLSL shaders.",
    },
    "creative_music": {
        "title": "Creative: Code-to-Music",
        "icon": "music",
        "description": "TuneLM-style Strudel live-coding composition, repair, and Web Audio synths.",
    },
    "webdev": {
        "title": "Web Development & UI",
        "icon": "layout",
        "description": "Aesthetic landing pages, mini desktop OS, interactive Kanban & live dashboards.",
    },
    "gamedev": {
        "title": "Game Dev & Physics",
        "icon": "gamepad",
        "description": "2D collision physics, Three.js 3D spatial apps, flight sim, and playable arcade games.",
    },
    "logic": {
        "title": "Logic & Anti-Heuristic",
        "icon": "brain",
        "description": "SimpleBench traps, physical common-sense, modified puzzles, ciphers, ARC grids, route optimization, and transaction replay.",
    },
    "math": {
        "title": "Math & Proof Critique",
        "icon": "sigma",
        "description": "AIME combinatorics, Markov probability, 3D optimization, proof critique, selection bias, and constrained counting.",
    },
    "coding": {
        "title": "Software Engineering",
        "icon": "code",
        "description": "Hard algorithms, async concurrency bug hunts, formal parsers, billing refactors, and SQL joins.",
    },
    "agentic_tools": {
        "title": "Agentic & Tool Use",
        "icon": "wrench",
        "description": "Parallel tool calls, multi-turn policy loops, coding verification, pagination, and error recovery.",
    },
    "long_context_factuality": {
        "title": "Long-Context & Abstention",
        "icon": "file-search",
        "description": "Incident analysis, factual abstention, policy precedence, and large archive joins.",
    },
    "writing_robustness": {
        "title": "Writing & Constraints",
        "icon": "feather",
        "description": "Strict token/word constraints, speculative worldbuilding, calibration checksums, and multilingual corrections.",
    },
    "vision": {
        "title": "Multimodal Vision",
        "icon": "eye",
        "description": "UI screenshot-to-HTML recreation, dense chart OCR/math, and visual architecture bug hunting.",
    },
}


def discover_models(models_dir: Path = MODELS_DIR) -> dict[str, ModelConfig]:
    """Load all model configs under `models/<ModelName>/config.yaml`."""
    models: dict[str, ModelConfig] = {}
    if not models_dir.exists():
        return models

    for child in sorted(models_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("_") or child.name.startswith("."):
            continue
        cfg_path = child / "config.yaml"
        if not cfg_path.exists():
            continue

        raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        raw.setdefault("name", child.name)

        # Load per-model .env / .env.local and root .env / .env.local without mutating global env
        env_values: dict[str, str | None] = {}
        for candidate in (
            child / ".env",
            child / ".env.local",
            ROOT_DIR / ".env",
            ROOT_DIR / ".env.local",
        ):
            if candidate.exists():
                for k, v in dotenv_values(candidate).items():
                    if v and not env_values.get(k):
                        env_values[k] = v

        api_key = raw.get("api_key")
        api_key_env = raw.get("api_key_env")
        if not api_key and api_key_env:
            api_key = env_values.get(api_key_env) or os.environ.get(api_key_env)
        raw["api_key"] = api_key

        cfg = ModelConfig(**raw, config_dir=child)
        models[cfg.name] = cfg
    return models


def resolve_model(
    name_or_alias: str, models: dict[str, ModelConfig] | None = None
) -> ModelConfig:
    """Resolve a model by folder name, model ID, or configured alias."""
    models = models if models is not None else discover_models()
    if name_or_alias in models:
        return models[name_or_alias]
    lowered = name_or_alias.lower()
    for cfg in models.values():
        if cfg.name.lower() == lowered or cfg.model.lower() == lowered:
            return cfg
        if any(a.lower() == lowered for a in cfg.aliases):
            # Return a shallow copy targeting the requested alias as the model ID
            return cfg.model_copy(update={"model": name_or_alias})
    available = ", ".join(sorted(models.keys())) or "(none)"
    raise KeyError(f"Unknown model '{name_or_alias}'. Available models: {available}")


def discover_tasks(suites_dir: Path = SUITES_DIR) -> list[TaskDefinition]:
    """Load all task definitions under `suites/<suite>/<task_id>/task.yaml`."""
    tasks: list[TaskDefinition] = []
    if not suites_dir.exists():
        return tasks

    for suite_dir in sorted(suites_dir.iterdir()):
        if not suite_dir.is_dir() or suite_dir.name.startswith("_") or suite_dir.name.startswith("."):
            continue
        for task_dir in sorted(suite_dir.iterdir()):
            if not task_dir.is_dir() or task_dir.name.startswith("_"):
                continue
            task_yaml = task_dir / "task.yaml"
            if not task_yaml.exists():
                continue
            raw: dict[str, Any] = yaml.safe_load(task_yaml.read_text(encoding="utf-8")) or {}
            raw.setdefault("id", task_dir.name)
            raw.setdefault("suite", suite_dir.name)
            tasks.append(TaskDefinition(**raw, task_dir=task_dir))
    by_id = {task.id: task for task in tasks}
    for task in tasks:
        if task.challenge_of:
            base = by_id.get(task.challenge_of)
            if base is None or base.suite != task.suite or base.challenge_of:
                raise ValueError(f"Invalid original task for {task.id}: {task.challenge_of}")
    return tasks


def filter_tasks(
    tasks: list[TaskDefinition],
    suites: list[str] | None = None,
    task_ids: list[str] | None = None,
    difficulty: str | None = None,
    tags: list[str] | None = None,
) -> list[TaskDefinition]:
    """Filter tasks by suite, exact IDs, difficulty, or tags."""
    out = tasks
    if suites:
        suite_set = {s.strip().lower() for s in suites}
        out = [t for t in out if t.suite.lower() in suite_set]
    if task_ids:
        id_set = {i.strip().lower() for i in task_ids}
        out = [t for t in out if t.id.lower() in id_set]
    if difficulty:
        out = [t for t in out if t.difficulty.lower() == difficulty.lower()]
    if tags:
        tag_set = {tg.strip().lower() for tg in tags}
        out = [t for t in out if tag_set.intersection({x.lower() for x in t.tags})]
    return out
