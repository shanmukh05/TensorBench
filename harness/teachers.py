"""Collect independent reference drafts without changing prompts, keys or scores."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from harness.api import Evaluation, select
from harness.providers import build_provider
from harness.tasks import incompatibility, model_fingerprint, prepare_task, task_fingerprint


async def draft_references(request: Evaluation, destination: Path) -> Path:
    models, tasks, _ = select(request)
    if not request.tasks or request.judges or request.trials != 1:
        raise ValueError("Select explicit task IDs and one trial without judges")
    for task in tasks:
        if task.tools_schema or task.multi_turn or task.artifact_type not in {"json", "text"}:
            raise ValueError(f"{task.id}: drafts require a single-turn JSON or text task without tools")
        for model in models:
            if reason := incompatibility(model, task):
                raise ValueError(f"{model.name} / {task.id}: {reason}")
    destination.mkdir(parents=True, exist_ok=False)
    sem = asyncio.Semaphore(request.concurrency)

    async def draft(provider, task):
        async with sem:
            with TemporaryDirectory() as tmp:
                _, prompt, _, messages, _ = prepare_task(task, Path(tmp), request.seed)
            reply = await provider.generate(
                messages, temperature=task.temperature, max_tokens=task.max_tokens
            )
            if (
                reply.error
                or reply.finish_reason.lower() in {"length", "max_tokens", "max_output_tokens"}
                or not reply.content.strip()
            ):
                raise RuntimeError(f"{provider.config.name} / {task.id}: incomplete teacher response")
            record = {
                "review": "unreviewed",
                "seed": request.seed,
                "task": task.id,
                "task_fingerprint": task_fingerprint(task),
                "teacher": provider.config.model,
                "teacher_fingerprint": model_fingerprint(provider.config),
                "prompt": prompt,
                "answer": reply.content,
                "usage": reply.usage.model_dump(),
            }
            path = destination / provider.config.name / f"{task.id}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    for model in models:
        provider = build_provider(model)
        try:
            async with asyncio.TaskGroup() as group:
                for task in tasks:
                    group.create_task(draft(provider, task))
        finally:
            await provider.aclose()
    return destination
