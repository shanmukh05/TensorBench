"""Public evaluation interface shared by Python, the CLI and local Studio."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from harness.models_schema import Identifier, ModelConfig, TaskDefinition, TaskRunResult
from harness.registry import RUNS_DIR, discover_models, discover_tasks, filter_tasks, resolve_model
from harness.runner import run_suite
from harness.tasks import incompatibility


class Evaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    models: list[str] = Field(min_length=1)
    tasks: list[str] = Field(default_factory=list)
    suites: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    difficulty: Literal["standard", "hard", "frontier"] | None = None
    paired: bool = False
    judges: list[str] = Field(default_factory=list)
    judge_mode: Literal["subjective", "all"] = "subjective"
    seed: int = 0
    trials: int = Field(1, ge=1)
    concurrency: int = Field(2, ge=1)
    max_tokens: int | None = Field(None, ge=1)
    browser: bool = False
    run_id: Identifier | None = None

    @model_validator(mode="after")
    def check_names(self):
        for values in (self.models, self.tasks, self.suites, self.tags, self.judges):
            if any(not item for item in values):
                raise ValueError("Empty selection")
        if self.run_id in {"latest", "latest_merged"}:
            raise ValueError("Reserved run name")
        return self


def select(request: Evaluation) -> tuple[list[ModelConfig], list[TaskDefinition], list[ModelConfig]]:
    catalog = discover_models()

    def resolve(names: list[str]) -> list[ModelConfig]:
        try:
            configs = [resolve_model(n, catalog) for n in names]
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        if len({m.name for m in configs}) != len(configs):
            raise ValueError("Duplicate model or alias in selection")
        return configs

    models = resolve(list(catalog) if request.models == ["all"] else request.models)
    judges = resolve(request.judges)
    tasks = discover_tasks()
    for label, requested, available in [
        ("task", request.tasks, [t.id for t in tasks]),
        ("suite", request.suites, [t.suite for t in tasks]),
        ("tag", request.tags, [tag for t in tasks for tag in t.tags]),
    ]:
        unknown = set(map(str.lower, requested)) - set(map(str.lower, available))
        if unknown:
            raise ValueError(f"Unknown {label}: {sorted(unknown)}")
    selected = filter_tasks(tasks, request.suites, request.tasks, request.difficulty, request.tags)
    if request.paired:
        ids = {t.id for t in selected}
        pairs = {
            t.id: t.challenge_of for t in tasks if t.challenge_of and (t.id in ids or t.challenge_of in ids)
        }
        selected = [t for t in tasks if t.id in pairs or t.id in pairs.values()]
    if not models or not selected:
        raise ValueError("No models or tasks matched the selection")
    if request.max_tokens:
        selected = [t.model_copy(update={"max_tokens": request.max_tokens}) for t in selected]
    return models, selected, judges


def plan(request: Evaluation) -> dict:
    models, tasks, judges = select(request)
    incompatible = {
        m.name: {t.id: reason for t in tasks if (reason := incompatibility(m, t))} for m in models
    }
    return {
        "models": [m.name for m in models],
        "tasks": [t.id for t in tasks],
        "judges": [m.name for m in judges],
        "trials": request.trials,
        "seed": request.seed,
        "candidate_trials": len(models) * len(tasks) * request.trials,
        "candidate_call_limit_before_retries": sum(t.max_turns if t.multi_turn else 1 for t in tasks)
        * len(models)
        * request.trials,
        "incompatible": {k: v for k, v in incompatible.items() if v},
        "missing_credentials": [m.name for m in models + judges if m.api_key_env and not m.api_key],
    }


async def evaluate(request: Evaluation, *, runs_dir: Path = RUNS_DIR) -> tuple[Path, list[TaskRunResult]]:
    """Resolve named configurations and execute a new run. Never resumes or overwrites."""
    models, tasks, judges = select(request)
    return await run_suite(
        models,
        tasks,
        runs_dir=runs_dir,
        run_id=request.run_id,
        seed=request.seed,
        trials=request.trials,
        concurrency=request.concurrency,
        enable_browser=request.browser,
        judge_model_cfgs=judges,
        judge_mode=request.judge_mode,
    )
