"""Offline catalog checks and a YAML-only starting point for contributors."""

from pathlib import Path

import yaml
from pydantic import TypeAdapter

from harness.evaluators.deterministic import load_task_module
from harness.models_schema import Identifier
from harness.registry import ROOT_DIR, discover_models, discover_tasks
from harness.tasks import prompt_for


def scaffold(suite: str, task_id: str) -> Path:
    validate_id = TypeAdapter(Identifier).validate_python
    target = ROOT_DIR / "suites" / validate_id(suite) / validate_id(task_id)
    if any(t.id.lower() == task_id.lower() for t in discover_tasks()):
        raise ValueError(f"Task already exists: {task_id}")
    target.mkdir(parents=True, exist_ok=False)
    path = target / "task.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "id": task_id,
                "suite": suite,
                "title": task_id.replace("_", " ").title(),
                "difficulty": "standard",
                "artifact_type": "json",
                "eval_modes": ["auto"],
                "tags": ["example"],
                "system_prompt": "Respond with one JSON object only.",
                "prompt": "A cart holds 8 books. Two are removed. Return the integer count in the field books.",
                "expected": {"answers": {"books": 6}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def validate_catalog(seed: int) -> dict:
    tasks = discover_tasks()
    models = discover_models()
    if not tasks:
        raise ValueError("No tasks discovered")
    for model in models.values():
        if model.provider == "custom" and not (model.config_dir / "adapter.py").is_file():
            raise ValueError(f"{model.name}: missing adapter.py")
        if model.provider == "azure_openai" and not (model.api_version and model.base_url):
            raise ValueError(f"{model.name}: Azure requires base_url and api_version")
    for task in tasks:
        try:
            module = load_task_module(task)
            prompt, ctx = prompt_for(task, module, seed)
            if not prompt.strip():
                raise ValueError("Empty prompt")
            if task.prompt_generator and (prompt, ctx) != prompt_for(task, module, seed):
                raise ValueError("Generator is not repeatable at the same seed")
            if task.multi_turn and task.tools_schema and not callable(getattr(module, "execute_tool", None)):
                raise ValueError("Missing execute_tool")
            if "judge" in task.eval_modes and not task.rubric:
                raise ValueError("Missing rubric")
            if "auto" in task.eval_modes and not callable(getattr(module, "verify", None)):
                if task.artifact_type == "json" and (ctx.get("expected") or task.expected.get("answers")):
                    continue
                if task.artifact_type not in {"strudel", "svg", "html", "glsl", "p5js"}:
                    raise ValueError("Missing deterministic grader or JSON answer key")
        except Exception as exc:
            raise ValueError(f"{task.id}: {exc}") from exc
    return {
        "models": len(models),
        "suites": len({t.suite for t in tasks}),
        "tasks": len(tasks),
        "generators": sum(bool(t.prompt_generator) for t in tasks),
        "seed": seed,
    }
