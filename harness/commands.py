"""Catalog authoring, local grading and teacher commands."""

import json
from pathlib import Path

import typer
import yaml

from harness.catalog import scaffold, validate_catalog
from harness.evaluators.deterministic import load_task_module, run_deterministic_verifier
from harness.extractor import extract_artifact
from harness.registry import discover_tasks
from harness.tasks import prompt_for


def validate(seed: int = 0) -> None:
    """Check all definitions, images, generators and grading hooks without model calls."""
    try:
        typer.echo(json.dumps(validate_catalog(seed)))
    except (ValueError, OSError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def new_eval(suite: str, task_id: str) -> None:
    """Create a runnable YAML task. Edit the example before submitting it."""
    try:
        typer.echo(scaffold(suite, task_id))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def score(
    task_id: str, answer: Path = typer.Argument(..., exists=True, dir_okay=False), seed: int = 0
) -> None:
    """Grade an existing single-turn JSON answer against its seeded input, offline."""
    task = next((t for t in discover_tasks() if t.id == task_id), None)
    if not task or task.artifact_type != "json" or task.multi_turn or task.tools_schema:
        raise typer.BadParameter("Select a single-turn JSON task without tools")
    _, context = prompt_for(task, load_task_module(task), seed)
    raw = answer.read_text(encoding="utf-8")
    artifact, _ = extract_artifact(raw, task.artifact_type)
    result = run_deterministic_verifier(task, raw, artifact, [], context)
    if not result or result.passed is None:
        raise typer.BadParameter(result.summary if result else "No deterministic grade")
    typer.echo(result.model_dump_json(indent=2))
    if not result.passed:
        raise typer.Exit(1)


def new_model(
    name: str,
    model: str,
    endpoint: str = typer.Option(..., "--endpoint"),
    base_url: str | None = None,
    api_version: str | None = None,
    key_env: str | None = None,
    vision: bool = False,
    tools: bool = False,
) -> None:
    """Create a model or judge config using a named endpoint. Supply a key variable name only."""
    from harness.endpoints import add_model

    try:
        typer.echo(add_model(name, model, endpoint, base_url, api_version, key_env, vision, tools))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def teach(
    models: str = typer.Option(..., "--models"),
    tasks: str = typer.Option(..., "--tasks"),
    name: str = typer.Option(..., "--name"),
    seed: int = 0,
    concurrency: int = 2,
) -> None:
    """Collect private, ungraded reference drafts from one or more teachers."""
    import asyncio

    from harness.api import Evaluation
    from harness.registry import ROOT_DIR
    from harness.teachers import draft_references

    try:
        if models.strip() == "all":
            raise ValueError("Name each teacher explicitly")
        request = Evaluation(
            models=models.split(","), tasks=tasks.split(","), run_id=name, seed=seed, concurrency=concurrency
        )
        path = asyncio.run(draft_references(request, ROOT_DIR / "drafts" / request.run_id))
    except (ValueError, FileExistsError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Unreviewed drafts in {path}")
