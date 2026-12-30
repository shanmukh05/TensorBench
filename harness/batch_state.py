"""Stable batching and resume invariants independent of remote transport."""

import hashlib
import json
from pathlib import Path

from harness.models_schema import ModelConfig, RunManifest, TaskDefinition
from harness.tasks import model_fingerprint, task_fingerprint


def signature(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def use_batch(model: ModelConfig, task: TaskDefinition) -> bool:
    if model.batch_api not in {"openai", "openrouter"} or task.multi_turn:
        return False
    if model.batch_api == "openrouter" and task.input_images:
        return False
    if model.batch_api == "openai" and model.defaults.use_max_completion_tokens and task.tools_schema:
        return False
    return True


def manifest_for(
    directory: Path,
    models: list[ModelConfig],
    tasks: list[TaskDefinition],
    seed: int,
    size: int,
    judge: ModelConfig | None,
) -> RunManifest:
    """Validate every task and route before mutating an existing run."""
    file = directory / "manifest.json"
    task_ids = [task.id for task in tasks]
    fingerprints = {t.id: task_fingerprint(t) for t in tasks}
    if not models or not tasks or size < 1 or len(fingerprints) != len(tasks):
        raise ValueError("Select nonempty models and unique tasks with a positive batch size")
    if len({m.name for m in models}) != len(models):
        raise ValueError("Duplicate candidate model")
    if file.exists():
        manifest = RunManifest.model_validate_json(file.read_text())
        if (
            manifest.seed != seed
            or manifest.batch_size != size
            or manifest.task_ids != task_ids
            or manifest.task_fingerprints != fingerprints
            or manifest.trials != 1
        ):
            raise ValueError(
                "Incompatible batch manifest, seed, ordering, task definitions or chunk size. Choose a new run ID."
            )
    else:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("Cannot resume a directory without a manifest")
        manifest = RunManifest(
            run_id=directory.name,
            seed=seed,
            batch_size=size,
            task_ids=task_ids,
            task_fingerprints=fingerprints,
            suites=sorted({t.suite for t in tasks}),
            challenge_pairs={t.id: t.challenge_of for t in tasks if t.challenge_of in task_ids},
        )
    for m in models:
        if m.batch_api in {"openai", "openrouter"} and m.provider != "openai_compat":
            raise ValueError("Chat batch transport requires provider=openai_compat")
        fingerprint = model_fingerprint(m)
        if m.name in manifest.models:
            if manifest.model_fingerprints.get(m.name) != fingerprint:
                raise ValueError(f"{m.name} changed. Choose a new run ID.")
        else:
            manifest.models.append(m.name)
        manifest.model_fingerprints[m.name] = fingerprint
        manifest.model_ids[m.name] = m.model
        manifest.output_budgets[m.name] = {
            t.id: t.max_tokens or (m.batch_max_tokens if use_batch(m, t) else None) or m.defaults.max_tokens
            for t in tasks
        }
    if judge:
        fingerprint = model_fingerprint(judge)
        if manifest.judge_fingerprints and manifest.judge_fingerprints != {judge.name: fingerprint}:
            raise ValueError("Batch judge changed. Use judge --rejudge-all or choose a new run ID.")
        manifest.judge_fingerprints[judge.name] = fingerprint
        if judge.name not in manifest.judge_models:
            manifest.judge_models.append(judge.name)
    return manifest
