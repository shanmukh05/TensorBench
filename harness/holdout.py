"""Operator-only evaluation and explicit release of a small, allowlisted scorecard."""

import asyncio
import json
import os
import secrets
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import typer
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from harness.evaluators.deterministic import load_task_module
from harness.models_schema import Identifier, ModelConfig, RunManifest, TaskDefinition, TaskRunResult
from harness.registry import PACKAGE_ROOT, ROOT_DIR, discover_models, discover_tasks
from harness.runner import run_suite
from harness.tasks import incompatibility, prompt_for

BOARD = ROOT_DIR / "leaderboard.json"
validate_id = TypeAdapter(Identifier).validate_python


class Row(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model: Identifier
    score: float = Field(ge=0, le=100, allow_inf_nan=False)


class Board(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    release: Identifier
    rows: list[Row] = Field(min_length=2)


def read_board() -> dict:
    """Never read private storage from the server, even when configured."""
    try:
        if BOARD.is_file() and not BOARD.is_symlink():
            return Board.model_validate_json(BOARD.read_bytes()).model_dump()
    except (OSError, ValueError):
        pass
    return {"rows": []}


def private_root() -> Path:
    path = os.environ.get("TENSORBENCH_PRIVATE_HOME")
    if not path:
        raise ValueError("Set TENSORBENCH_PRIVATE_HOME to a separate private pack")
    root = Path(path).expanduser().resolve()
    if any(root.is_relative_to(p) or p.is_relative_to(root) for p in (ROOT_DIR, PACKAGE_ROOT)):
        raise ValueError("Private storage must be outside public workspaces")
    if not (root / ".tensorbench-private").is_file() or (root / "records").is_symlink():
        raise ValueError("Missing private pack marker or unsafe storage")
    if os.name == "posix" and root.stat().st_mode & 0o077:
        raise ValueError("Restrict access to the pack with chmod 700")
    return root


def local_models(names: list[str]) -> list[ModelConfig]:
    catalog = discover_models()
    if len(set(names)) < 2 or len(set(names)) != len(names) or not set(names) <= catalog.keys():
        raise ValueError("Choose at least two distinct registered local model names")
    models = []
    for name in names:
        model = catalog[name]
        url = urlsplit(model.base_url or "")
        if (
            model.provider != "openai_compat"
            or url.scheme not in {"http", "https"}
            or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.username is not None
            or url.query
            or url.fragment
            or model.profile.parameters_b is None
            or model.profile.parameters_b >= 50
        ):
            raise ValueError("Holdouts require loopback OpenAI-compatible presets under 50B")
        host = "[::1]" if url.hostname == "::1" else "127.0.0.1"
        port = f":{url.port}" if url.port else ""
        models.append(model.model_copy(update={"base_url": f"{url.scheme}://{host}{port}{url.path}"}))
    return models


def private_tasks(root: Path, models: list[ModelConfig], seed: int) -> list[TaskDefinition]:
    folder = root / "suites"
    if folder.is_symlink() or any(p.is_symlink() for p in folder.rglob("*")):
        raise ValueError("Private packs cannot contain symlinks")
    tasks = discover_tasks(folder, private=True)
    public = {t.id.casefold() for t in discover_tasks()}
    if not tasks or any(t.id.casefold() in public for t in tasks):
        raise ValueError("Supply a separate holdout with unique task IDs")
    seen = set()
    for task in tasks:
        if (
            task.artifact_type != "json"
            or task.eval_modes != ["auto"]
            or task.tools_schema
            or task.multi_turn
            or task.input_images
            or any(incompatibility(m, task) for m in models)
        ):
            raise ValueError("Use deterministic single-turn JSON tasks supported by every candidate")
        module = load_task_module(task)
        prompt, context = prompt_for(task, module, seed)
        if not prompt.strip() or prompt in seen or (prompt, context) != prompt_for(task, module, seed):
            raise ValueError("Empty, duplicate or unstable holdout prompt")
        if not (
            context.get("expected")
            or task.expected.get("answers")
            or callable(getattr(module, "verify", None))
        ):
            raise ValueError("Missing private grading rule")
        seen.add(prompt)
    return tasks


def aggregate(manifest: RunManifest, results: list[TaskRunResult]) -> Board:
    """Require the full cohort and average trials within task, tasks within suite, then suites."""
    pending = {(m, t) for m in manifest.models for t in manifest.task_ids}
    inputs = {}
    scores = defaultdict(lambda: defaultdict(list))
    if manifest.split != "private" or manifest.judge_models or not pending:
        raise ValueError("Expected a private evaluation")
    for result in results:
        key = result.model_name, result.task_id
        trials = result.trials or [result.model_dump()]
        if (
            result.split != "private"
            or key not in pending
            or result.model_id != manifest.model_ids.get(result.model_name)
            or not result.prompt_used
            or inputs.setdefault(result.task_id, (result.suite, result.prompt_used))
            != (result.suite, result.prompt_used)
            or result.suite not in manifest.suites
            or result.status != "completed"
            or result.final_score is None
            or len(trials) != manifest.trials
            or any(
                t["status"] != "completed" or t["final_score"] is None or not 0 <= t["final_score"] <= 1
                for t in trials
            )
        ):
            raise ValueError("Incomplete or invalid grades. No release was prepared")
        pending.remove(key)
        scores[result.model_name][result.suite].append(fmean(t["final_score"] for t in trials))
    if pending or any(set(values) != set(manifest.suites) for values in scores.values()):
        raise ValueError("Missing cohort results")
    rows = [
        Row(model=name, score=round(100 * fmean(fmean(v) for v in groups.values()), 2))
        for name, groups in scores.items()
    ]
    return Board(release=manifest.run_id, rows=sorted(rows, key=lambda r: (-r.score, r.model)))


def holdout(
    release: str = typer.Option(...),
    models: str = typer.Option(...),
    trials: int = typer.Option(3, min=1),
    execute: bool = typer.Option(False, "--execute"),
) -> None:
    """Preview a full private cohort. Only --execute makes inference requests."""
    try:
        root = private_root()
        validate_id(release)
        selected = local_models([n.strip() for n in models.split(",")])
        seed = secrets.randbits(63)
        tasks = private_tasks(root, selected, seed)
        records = root / "records"
        if (records / release).exists():
            raise ValueError("Release already exists")
        typer.echo(f"{len(tasks) * len(selected) * trials} local candidate calls before retries")
        if not execute:
            return
        folder, results = asyncio.run(
            run_suite(
                selected,
                tasks,
                runs_dir=records,
                run_id=release,
                seed=seed,
                trials=trials,
                concurrency=1,
                private=True,
            )
        )
        manifest = RunManifest.model_validate_json((folder / "manifest.json").read_bytes())
        board = aggregate(manifest, results)
        (folder / "candidate.json").write_text(board.model_dump_json())
        typer.echo("Private cohort complete. Review with release-board before making scores visible.")
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def release_board(release: str, apply: bool = typer.Option(False, "--apply")) -> None:
    """Preview a completed holdout. --apply replaces only the local aggregate board."""
    try:
        folder = private_root() / "records" / validate_id(release)
        if folder.is_symlink():
            raise ValueError("Unsafe release location")
        candidate = Board.model_validate_json((folder / "candidate.json").read_bytes())
        manifest = RunManifest.model_validate_json((folder / "manifest.json").read_bytes())
        if manifest.split != "private" or manifest.run_id != release or candidate.release != release:
            raise ValueError("Wrong release or split")
        results = [
            TaskRunResult.model_validate_json(
                (folder / validate_id(name) / validate_id(task) / "result.json").read_bytes()
            )
            for name in manifest.models
            for task in manifest.task_ids
        ]
        if aggregate(manifest, results) != candidate:
            raise ValueError("Saved grades differ from the completed cohort")
        payload = json.dumps(candidate.model_dump(), indent=2)
        typer.echo(payload)
        if apply:
            with NamedTemporaryFile("w", dir=ROOT_DIR, prefix=".board-", delete=False) as f:
                f.write(payload)
            os.replace(f.name, BOARD)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
