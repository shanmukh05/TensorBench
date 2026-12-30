"""Discovery and loading for Models (`models/*`) and TestSuites (`suites/*/*`)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

from harness.models_schema import ModelConfig, TaskDefinition

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
# Wheels keep bundled examples read-only and write to the selected workspace.
ROOT_DIR = Path(
    os.environ.get(
        "TENSORBENCH_HOME", PACKAGE_ROOT if (PACKAGE_ROOT / "pyproject.toml").is_file() else Path.cwd()
    )
).resolve()


def _catalog_dir(name: str) -> Path:
    local = ROOT_DIR / name
    return local if local.is_dir() else PACKAGE_ROOT / name


if (ROOT_DIR / ".tensorbench-private").exists():
    raise RuntimeError("Private packs cannot be used as public TensorBench workspaces")


MODELS_DIR = _catalog_dir("models")
SUITES_DIR = _catalog_dir("suites")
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
    "local_inference": {
        "title": "Local Inference Planning",
        "icon": "cpu",
        "description": "Compute paged cache limits and select feasible mixed-precision deployments.",
    },
    "data_privacy": {
        "title": "Privacy & Data Handling",
        "icon": "shield",
        "description": "Reconcile consent revisions and suppress small counts in synthetic local reports.",
    },
    "spatial_reasoning": {
        "title": "Spatial Reasoning",
        "icon": "box",
        "description": "Track three-dimensional orientations and simulate drainage on elevation maps.",
    },
    "vision": {
        "title": "Multimodal Vision",
        "icon": "eye",
        "description": "UI screenshot-to-HTML recreation, dense chart OCR/math, and visual architecture bug hunting.",
    },
}


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError(f"Duplicate YAML key near {node.start_mark}")
        return result


def _load_yaml(path: Path) -> dict[str, Any]:
    raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Expected a nonempty mapping in {path}")
    return raw


def discover_models(models_dir: Path = MODELS_DIR) -> dict[str, ModelConfig]:
    """Load all model configs under `models/<ModelName>/config.yaml`."""
    models: dict[str, ModelConfig] = {}
    if models_dir == MODELS_DIR and models_dir != PACKAGE_ROOT / "models":
        models.update(discover_models(PACKAGE_ROOT / "models"))
    if not models_dir.exists():
        return models

    for child in sorted(models_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("_") or child.name.startswith("."):
            continue
        cfg_path = child / "config.yaml"
        if not cfg_path.exists():
            continue

        raw: dict[str, Any] = _load_yaml(cfg_path)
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

        if any(
            str(k).lower() in {"authorization", "x-api-key", "api-key", "x-goog-api-key"}
            for k in raw.get("extra_headers", {})
        ):
            raise ValueError(f"Use api_key_env or a custom adapter for authentication in {cfg_path}")
        if "api_key" in raw:
            raise ValueError(f"Use api_key_env instead of embedding credentials in {cfg_path}")
        cfg = ModelConfig(**raw, config_dir=child)
        if cfg.api_key_env:
            cfg.api_key = os.environ.get(cfg.api_key_env) or env_values.get(cfg.api_key_env)
        if cfg.name.casefold() in {name.casefold() for name in models}:
            raise ValueError(f"Duplicate model name in {cfg_path}")
        models[cfg.name] = cfg
    return models


def resolve_model(name_or_alias: str, models: dict[str, ModelConfig] | None = None) -> ModelConfig:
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


def discover_tasks(suites_dir: Path = SUITES_DIR, *, private: bool = False) -> list[TaskDefinition]:
    """Load all task definitions under `suites/<suite>/<task_id>/task.yaml`."""
    if (suites_dir.resolve().parent / ".tensorbench-private").exists() != private:
        raise ValueError("Task pack visibility mismatch")
    tasks: list[TaskDefinition] = []
    if suites_dir == SUITES_DIR and suites_dir != PACKAGE_ROOT / "suites":
        tasks.extend(discover_tasks(PACKAGE_ROOT / "suites"))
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
            raw: dict[str, Any] = _load_yaml(task_yaml)
            if raw.get("split", "public") != ("private" if private else "public"):
                raise ValueError("Task visibility must match its pack")
            raw.setdefault("id", task_dir.name)
            raw.setdefault("suite", suite_dir.name)
            task = TaskDefinition(**raw, task_dir=task_dir)
            if task.id != task_dir.name or task.suite != suite_dir.name:
                raise ValueError(f"Task ID and suite must match the path {task_yaml}")
            for rel in task.input_images:
                image = (task_dir / rel).resolve()
                if not image.is_relative_to(task_dir.resolve()) or not image.is_file():
                    raise ValueError(f"{task.id}: missing or external image {rel}")
            tasks.append(task)
            if private:
                continue
            SUITE_METADATA.setdefault(
                task.suite,
                {
                    "title": task.suite.replace("_", " ").title(),
                    "icon": "folder",
                    "description": "",
                },
            )
    if len({t.id.casefold() for t in tasks}) != len(tasks):
        raise ValueError("Task IDs must be unique across suites")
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
