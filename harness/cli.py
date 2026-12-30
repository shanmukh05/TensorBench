"""Command-line interface for TensorBench (`list`, `check-models`, `run`, `judge`, `summary`, `export-static`, `docs`, `serve`)."""

from __future__ import annotations

import asyncio
import json
import statistics
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from harness import commands, holdout
from harness.api import Evaluation, plan, select
from harness.evaluators.judge import should_judge_task
from harness.export_static import export_static_studio
from harness.models_schema import RunManifest, TaskRunResult
from harness.probe import probe
from harness.providers import build_provider
from harness.registry import (
    ROOT_DIR,
    RUNS_DIR,
    discover_models,
    discover_tasks,
    filter_tasks,
    resolve_model,
)
from harness.runner import judge_saved_task, run_suite

app = typer.Typer(
    name="tensorbench",
    help="TensorBench — Local AI evaluation and comparison for small language models",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
console = Console()
app.command()(commands.validate)
app.command()(commands.new_eval)
app.command()(commands.new_model)
app.command()(commands.score)
app.command()(commands.teach)
app.command()(probe)
app.command()(holdout.holdout)
app.command()(holdout.release_board)


def _csv(value: str | None) -> list[str]:
    return [item.strip() for item in value.split(",")] if value is not None else []


def _resolve_run_dir(run_id: str) -> Path:
    if run_id == "latest":
        runs = sorted(RUNS_DIR.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime_ns)
        if not runs:
            raise typer.BadParameter("No runs found in `runs/`.")
        return runs[-1].parent
    if Path(run_id).name != run_id or run_id in (".", "..", ""):
        raise typer.BadParameter("Invalid run ID")
    p = RUNS_DIR / run_id
    if not p.exists():
        raise typer.BadParameter(f"Run directory not found: {p}")
    return p


@app.command("list")
def list_inventory(
    suite: Optional[str] = typer.Option(None, "--suite", "-s", help="Filter tasks by suite name"),
    tags: Optional[str] = typer.Option(None, "--tags", help="Match any comma-separated tag"),
) -> None:
    """List all registered models and TestSuite tasks."""
    models = discover_models()
    m_table = Table(title="Registered Models (models/*)", show_lines=True)
    m_table.add_column("Name", style="bold cyan")
    m_table.add_column("Provider")
    m_table.add_column("Model ID")
    m_table.add_column("Vision")
    m_table.add_column("API Key")
    m_table.add_column("Aliases")
    for cfg in models.values():
        key_status = "[green]loaded[/green]" if cfg.api_key else "[yellow]missing[/yellow]"
        vis_status = "[green]yes[/green]" if cfg.capabilities.vision else "[dim]no[/dim]"
        m_table.add_row(
            cfg.name,
            cfg.provider,
            cfg.model,
            vis_status,
            key_status,
            ", ".join(cfg.aliases) or "-",
        )
    console.print(m_table)

    tasks = filter_tasks(
        discover_tasks(), suites=[suite] if suite else None, tags=tags.split(",") if tags else None
    )

    t_table = Table(
        title=f"TestSuite Tasks ({len(tasks)} total across {len({t.suite for t in tasks})} suites)"
    )
    t_table.add_column("Suite", style="magenta")
    t_table.add_column("Task ID", style="bold green")
    t_table.add_column("Title")
    t_table.add_column("Type", style="cyan")
    t_table.add_column("Diff")
    t_table.add_column("Eval")
    for t in tasks:
        t_table.add_row(
            t.suite,
            t.id,
            t.title,
            t.artifact_type,
            t.difficulty,
            ",".join(t.eval_modes),
        )
    console.print(t_table)


@app.command("check-models")
def check_models(
    models: str = typer.Option(..., "--models", "-m", help="Comma-separated model names or 'all'"),
) -> None:
    """Ping registered model endpoints to verify API keys and connectivity."""
    all_models = discover_models()
    selected = (
        list(all_models.values())
        if models.strip().lower() == "all"
        else [resolve_model(m.strip(), all_models) for m in models.split(",") if m.strip()]
    )

    async def _run() -> None:
        failed = False
        for cfg in selected:
            provider = build_provider(cfg)
            console.print(f"Checking [bold cyan]{cfg.name}[/bold cyan] ({cfg.model}) ...")
            try:
                ok, msg = await provider.healthcheck()
            finally:
                await provider.aclose()
            if ok:
                console.print(f"  [bold green]PASS[/bold green] {msg}")
            else:
                console.print(f"  [bold red]FAIL[/bold red] {msg}")
                failed = True
        if failed:
            raise typer.Exit(1)

    asyncio.run(_run())


@app.command("run")
def run_benchmark(
    models: str = typer.Option(..., "--models", "-m", help="Comma-separated model names/aliases or 'all'"),
    suites: Optional[str] = typer.Option(None, "--suites", "-s", help="Comma-separated suite names"),
    tasks: Optional[str] = typer.Option(None, "--tasks", "-t", help="Comma-separated task IDs"),
    tags: Optional[str] = typer.Option(
        None, "--tags", help="Match any comma-separated tag, e.g. core, baseline, stretch, seeded, challenge"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Print the selection without model calls or writes"
    ),
    paired: bool = typer.Option(
        False, "--paired", help="Run matching challenges and their baseline tasks together"
    ),
    max_tokens: Optional[int] = typer.Option(
        None, "--max-tokens", min=1, help="Common output budget per model call"
    ),
    seed: int = typer.Option(
        0, "--seed", help="Input variant for seeded prompts (shared across models and trials)"
    ),
    difficulty: Optional[str] = typer.Option(None, "--difficulty", "-d", help="standard | hard | frontier"),
    judge: Optional[str] = typer.Option(
        None,
        "--judge",
        "-j",
        help="Comma-separated judge model(s), e.g. GeminiFlashJudge or GeminiFlashJudge,GeminiProJudge",
    ),
    judge_mode: str = typer.Option(
        "subjective", "--judge-mode", help="'subjective' (only visual/creative/writing tasks) or 'all'"
    ),
    browser: bool = typer.Option(
        False, "--browser", help="Capture Playwright screenshots (desktop/frame2/mobile) & JS console errors"
    ),
    trials: int = typer.Option(
        1, "--trials", "-k", min=1, help="Number of trials per task for pass@k consistency"
    ),
    concurrency: int = typer.Option(2, "--concurrency", "-c", help="Max parallel model requests"),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Custom run folder ID"),
) -> None:
    """Run selected TestSuites against one or more registered models."""
    try:
        request = Evaluation(
            models=_csv(models),
            tasks=_csv(tasks),
            suites=_csv(suites),
            tags=_csv(tags),
            paired=paired,
            max_tokens=max_tokens,
            seed=seed,
            difficulty=difficulty,
            judges=_csv(judge),
            judge_mode=judge_mode,
            browser=browser,
            trials=trials,
            concurrency=concurrency,
            run_id=run_id,
        )
        if dry_run:
            typer.echo(json.dumps(plan(request), indent=2))
            return
        selected_models, selected_tasks, judge_cfgs = select(request)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if run_id and (RUNS_DIR / run_id).exists():
        raise typer.BadParameter("Run directory already exists. Choose a new run ID.")
    if (not browser or not any(j.capabilities.vision for j in judge_cfgs)) and any(
        "render" in t.eval_modes for t in selected_tasks
    ):
        console.print("[yellow]Visual scoring requires --browser and a vision judge.[/yellow]")

    console.print(
        f"[bold]Starting TensorBench run[/bold]: "
        f"[cyan]{len(selected_models)}[/cyan] model(s) × [green]{len(selected_tasks)}[/green] task(s) "
        f"(trials={trials}, concurrency={concurrency}, browser={browser}, "
        f"judge={','.join(j.name for j in judge_cfgs) or 'off'}, mode={judge_mode}, seed={seed})"
    )

    def _on_done(res: TaskRunResult) -> None:
        score_str = f"{res.final_score * 100:.0f}%" if res.final_score is not None else "manual"
        verif_str = (
            "[green]PASS[/green]"
            if (res.verification and res.verification.passed is True)
            else (
                "[red]FAIL[/red]"
                if (res.verification and res.verification.passed is False)
                else "[dim]-[/dim]"
            )
        )
        if res.trials:
            count = sum(t["passed"] is True for t in res.trials)
            verif_str = f"{count}/{len(res.trials)}" if res.trial_pass_rate is not None else "-"
        j_str = ""
        if res.judge and not res.judge.error:
            eye = "👁 " if res.judge.visually_judged else ""
            j_str = f" | judge={eye}{res.judge.overall_score}/10"
        latency, tokens = res.latency_seconds, res.usage.completion_tokens
        truncations = int(res.truncated)
        if res.trials:
            j_str = ""
            latency = statistics.mean(t["latency_seconds"] for t in res.trials)
            tokens = round(statistics.mean(t["completion_tokens"] for t in res.trials))
            truncations = sum(t["truncated"] for t in res.trials)
        trunc = f" [yellow]TRUNC ×{truncations}[/yellow]" if truncations else ""
        if res.browser_render:
            if res.browser_render.error:
                console.print(f"  [red]Render failed[/red] {res.browser_render.error}")
            for name, ok in res.browser_render.interactions.items():
                console.print(f"  {res.task_id} {name} {'PASS' if ok else 'FAIL'}")
        if res.judge and res.judge.error:
            console.print(f"  [yellow]Judge unavailable[/yellow] {res.judge.error}")
        if res.status == "error":
            console.print(f"  [red]ERR[/red]  {res.model_name} | {res.task_id} -> {res.error}")
        else:
            console.print(
                f"  [green]DONE[/green] {res.model_name:16s} | {res.task_id:28s} | "
                f"verif={verif_str}{j_str} | score=[bold]{score_str}[/bold] | "
                f"{latency:.1f}s | {tokens} tok{trunc}"
            )

    run_dir, results = asyncio.run(
        run_suite(
            models=selected_models,
            seed=seed,
            tasks=selected_tasks,
            run_id=run_id,
            concurrency=concurrency,
            enable_browser=browser,
            judge_model_cfgs=judge_cfgs,
            judge_mode=judge_mode,
            trials=trials,
            on_task_complete=_on_done,
        )
    )

    console.print(f"\n[bold green]Run saved to:[/bold green] {run_dir}")
    _print_run_summary(run_dir)
    if any(r.status == "error" or any(t["status"] == "error" for t in r.trials) for r in results):
        raise typer.Exit(1)
    console.print("[dim]Launch Interactive Studio:[/dim] [bold cyan]uv run harness serve[/bold cyan]")
    console.print(
        "[dim]Export static X-shareable demo:[/dim] [bold cyan]uv run harness export-static[/bold cyan]"
    )


@app.command("judge")
def judge_existing_run(
    run_id: str = typer.Option("latest", "--run", "-r", help="Run ID or 'latest'"),
    judge: str = typer.Option(
        ..., "--judge", "-j", help="Comma-separated judge model(s), e.g. GeminiFlashJudge"
    ),
    judge_mode: str = typer.Option("subjective", "--judge-mode", help="'subjective' or 'all'"),
    only_unjudged: bool = typer.Option(True, "--only-unjudged/--rejudge-all"),
) -> None:
    """Run multimodal VLM / LLM-as-a-Judge retroactively on an existing run."""
    run_dir = _resolve_run_dir(run_id)
    all_models = discover_models()
    j_cfgs = [resolve_model(j.strip(), all_models) for j in judge.split(",") if j.strip()]
    if not j_cfgs or len({j.name for j in j_cfgs}) != len(j_cfgs) or judge_mode not in {"subjective", "all"}:
        raise typer.BadParameter("Choose distinct judges and mode subjective or all")
    j_providers = [(c.name, build_provider(c)) for c in j_cfgs]
    task_map = {t.id: t for t in discover_tasks()}

    result_files = sorted(run_dir.glob("*/*/result.json"))
    console.print(
        f"Judging [cyan]{len(result_files)}[/cyan] outputs in {run_dir.name} "
        f"with [bold]{', '.join(c.name for c in j_cfgs)}[/bold] (mode={judge_mode})..."
    )

    async def _run() -> None:
        for rf in result_files:
            res = TaskRunResult.model_validate_json(rf.read_text(encoding="utf-8"))
            if res.status == "error":
                continue
            if not res.trials and only_unjudged and res.judge and not res.judge.error:
                continue
            task = task_map.get(res.task_id)
            if not task or not should_judge_task(task, judge_mode):
                continue
            res = await judge_saved_task(rf, task, j_providers, only_unjudged)
            console.print(f"  {res.model_name} | {res.task_id} -> {res.final_score}")

    async def grade_and_close() -> None:
        try:
            await _run()
        finally:
            for _, provider in j_providers:
                await provider.aclose()

    asyncio.run(grade_and_close())
    _print_run_summary(run_dir)


@app.command("run-batch")
def run_batch_cmd(
    models: str = typer.Option(..., "--models", "-m", help="Comma-separated model names/aliases"),
    suites: Optional[str] = typer.Option(None, "--suites", "-s", help="Comma-separated suite names"),
    tasks: Optional[str] = typer.Option(None, "--tasks", "-t", help="Comma-separated task IDs"),
    judge: Optional[str] = typer.Option(
        None, "--judge", "-j", help="Optional Gemini or OpenRouter batch judge"
    ),
    batch_size: int = typer.Option(32, "--batch-size", min=1),
    tags: Optional[str] = typer.Option(None, "--tags"),
    paired: bool = typer.Option(False, "--paired"),
    sync_fallback: bool = typer.Option(
        False, "--sync-fallback", help="Retry failed batch items at sync rates"
    ),
    judge_mode: str = typer.Option("subjective", "--judge-mode", help="'subjective' or 'all'"),
    browser: bool = typer.Option(
        False, "--browser/--no-browser", help="Capture Playwright screenshots & interactions"
    ),
    concurrency: int = typer.Option(4, "--concurrency", "-c", help="Concurrency for sync/multi-turn tasks"),
    run_id: str = typer.Option(..., "--run-id", help="Run folder ID (resumable if it already exists)"),
    seed: int = typer.Option(0, "--seed", help="Prompt generator seed"),
) -> None:
    """Run models using Batch APIs (OpenAI / OpenRouter) for single-turn tasks + sync for multi-turn + Gemini Batch Judge."""
    from harness.batch_runner import run_hybrid_batch_suite

    try:
        request = Evaluation(
            models=_csv(models),
            suites=_csv(suites),
            tasks=_csv(tasks),
            tags=_csv(tags),
            paired=paired,
            seed=seed,
            run_id=run_id,
            judges=[judge] if judge else [],
            judge_mode=judge_mode,
            concurrency=concurrency,
        )
        selected_models, selected_tasks, judges = select(request)
        judge_cfg = judges[0] if judges else None
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(
        f"[bold]Starting Hybrid Batch Run[/bold] `{run_id}`: "
        f"[cyan]{len(selected_models)}[/cyan] model(s) × [green]{len(selected_tasks)}[/green] task(s) | "
        f"judge=[bold]{judge_cfg.name if judge_cfg else 'off'}[/bold]"
    )
    try:
        run_dir = asyncio.run(
            run_hybrid_batch_suite(
                selected_models,
                selected_tasks,
                run_id=run_id,
                judge_cfg=judge_cfg,
                judge_mode=judge_mode,
                enable_browser=browser,
                sync_concurrency=concurrency,
                batch_size=batch_size,
                sync_fallback=sync_fallback,
                seed=seed,
                log=lambda msg: console.print(msg),
            )
        )
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"\n[bold green]Batch run saved to:[/bold green] {run_dir}")
    _print_run_summary(run_dir)
    if any(
        TaskRunResult.model_validate_json(f.read_text()).status == "error"
        for f in run_dir.glob("*/*/result.json")
    ):
        raise typer.Exit(1)


@app.command("judge-batch")
def judge_batch_cmd(
    run_id: str = typer.Option("latest", "--run", "-r", help="Run ID or 'latest'"),
    judge: str = typer.Option(
        ..., "--judge", "-j", help="Batch judge model name (Gemini4NeonJudge or Gemini4NeonJudgeOR)"
    ),
    judge_mode: str = typer.Option("subjective", "--judge-mode", help="'subjective' or 'all'"),
    models: Optional[str] = typer.Option(
        None, "--models", "-m", help="Optional comma-separated model names to judge"
    ),
    hf_repo: Optional[str] = typer.Option(
        None, "--hf-repo", help="HF Dataset repo to stage public screenshot URLs for OpenRouter Batch Judge"
    ),
    only_unjudged: bool = typer.Option(True, "--only-unjudged/--rejudge-all"),
) -> None:
    """Batch-judge an existing run via Gemini Direct Batch API or OpenRouter Batch API (provider pricing applies)."""
    from harness.batch_runner import run_batch_judge

    run_dir = _resolve_run_dir(run_id)
    all_models = discover_models()
    judge_cfg = resolve_model(judge.strip(), all_models)
    task_map = {t.id: t for t in discover_tasks()}
    m_filter = {x.strip() for x in models.split(",") if x.strip()} if models else None
    asyncio.run(
        run_batch_judge(
            run_dir,
            judge_cfg,
            task_map,
            judge_mode=judge_mode,
            only_unjudged=only_unjudged,
            models_filter=m_filter,
            hf_image_repo=hf_repo if judge_cfg.batch_api == "openrouter" else None,
            log=lambda msg: console.print(msg),
        )
    )
    _print_run_summary(run_dir)


@app.command("export-static")
def export_static_cmd(
    run_id: str = typer.Option(
        "latest_merged", "--run", "-r", help="Run ID or 'latest_merged' (all models merged)"
    ),
    out: Path = typer.Option(
        ROOT_DIR / "dist_showcase", "--out", "-o", help="Output folder for static website"
    ),
    hf_repo: Optional[str] = typer.Option(
        None,
        "--hf-repo",
        help="Load runs dynamically from a Hugging Face Dataset (e.g. tensorfiend/tensorbench)",
    ),
    hf_revision: str = typer.Option("main", "--hf-revision", help="Hugging Face dataset branch/revision"),
) -> None:
    """Export a static Interactive Studio site (self-contained or backed by a Hugging Face Dataset)."""
    target = export_static_studio(run_id, out, hf_repo=hf_repo, hf_revision=hf_revision)
    console.print(f"[bold green]Static Interactive Studio exported to:[/bold green] {target}")
    if hf_repo:
        console.print(f"[dim]Data source:[/dim] https://huggingface.co/datasets/{hf_repo} ({hf_revision})")
    console.print(f"[dim]Preview locally:[/dim] python3 -m http.server -d {target} 8080")


@app.command("publish-hf")
def publish_hf_cmd(
    run_id: str = typer.Option("latest", "--run", "-r", help="Run ID under runs/ or 'latest'"),
    repo: str = typer.Option(..., "--repo", help="HF Dataset repo name or 'owner/name'"),
    models: Optional[str] = typer.Option(
        None, "--models", "-m", help="Optional comma-separated model names to publish"
    ),
    private: bool = typer.Option(False, "--private", help="Create the HF Dataset as private"),
) -> None:
    """Publish a run under <ModelName>/<run_id>/ to a Hugging Face Dataset and update index.json."""
    from harness.hf_publish import publish_run_to_hf

    resolved_dir = _resolve_run_dir(run_id)
    model_list = [x.strip() for x in models.split(",") if x.strip()] if models else None
    repo_id, entries = publish_run_to_hf(
        resolved_dir.name, repo=repo, private=private, models_filter=model_list
    )
    console.print(
        f"[bold green]Published to Hugging Face Dataset:[/bold green] https://huggingface.co/datasets/{repo_id}"
    )
    for e in entries:
        sc = f"{e['mean_score'] * 100:.1f}%" if e.get("mean_score") is not None else "—"
        console.print(f"  [cyan]{e['base_path']}[/cyan] · {e['result_count']} tasks · score={sc}")


@app.command("docs")
def build_docs_cmd(
    out: Path = typer.Option(
        ROOT_DIR / "docs" / "testsuite_catalog.html", "--out", "-o", help="Output HTML file path"
    ),
) -> None:
    """Generate the visual HTML TestSuite documentation catalog with block diagrams & task visuals."""
    from scripts.generate_docs import generate_html_catalog

    target = generate_html_catalog(out)
    console.print(f"[bold green]Visual HTML TestSuite documentation generated:[/bold green] {target}")


@app.command("metrics")
def metrics_cmd(run_id: str = typer.Option("latest", "--run", "-r")) -> None:
    """Report matched quality, reliability and measured trial distributions in JSON."""
    from harness.metrics import report
    try:
        typer.echo(json.dumps(report(_resolve_run_dir(run_id)), indent=2, allow_nan=False))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("summary")
def summary_cmd(
    run_id: str = typer.Option("latest", "--run", "-r", help="Run ID or 'latest'"),
) -> None:
    """Print a scorecard table for a saved run."""
    run_dir = _resolve_run_dir(run_id)
    _print_run_summary(run_dir)


def _print_run_summary(run_dir: Path) -> None:
    results = [
        TaskRunResult.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(run_dir.glob("*/*/result.json"))
    ]
    if not results:
        console.print("[yellow]No results found in run.[/yellow]")
        return

    by_model: dict[str, list[TaskRunResult]] = {}
    for r in results:
        by_model.setdefault(r.model_name, []).append(r)

    table = Table(title=f"Run Summary — {run_dir.name}")
    table.add_column("Model", style="bold cyan")
    table.add_column("Scored")
    table.add_column("Auto trials")
    k = max(len(x.trials) for x in results)
    if k > 1:
        table.add_column(f"Pass@{k}")
        table.add_column(f"Pass^{k}")
    table.add_column("Mean score", style="bold green")
    table.add_column("Errors")
    table.add_column("Trunc")
    table.add_column("Avg sec")
    table.add_column("Avg tok")
    for m_name, items in by_model.items():
        trials = [t for result in items for t in result.attempts()]
        flags = [t["passed"] for t in trials if t["passed"] is not None]
        passes = [x.pass_at_k for x in items if x.pass_at_k is not None]
        consistent = [
            all(t["passed"] for t in x.trials) for x in items if x.trials and x.pass_at_k is not None
        ]
        scores = [x.final_score for x in items if x.final_score is not None]
        table.add_row(
            m_name,
            f"{len(scores)}/{len(items)}",
            f"{sum(flags)}/{len(flags)}" if flags else "-",
            *(
                [
                    f"{sum(passes)}/{len(passes)}" if passes else "-",
                    f"{sum(consistent)}/{len(consistent)}" if consistent else "-",
                ]
                if k > 1
                else []
            ),
            f"{statistics.mean(scores):.1%}" if scores else "-",
            str(sum(t.get("status") == "error" for t in trials)),
            str(sum(t["truncated"] for t in trials)),
            f"{statistics.mean(t['latency_seconds'] for t in trials):.1f}",
            f"{statistics.mean(t['completion_tokens'] for t in trials):.0f}",
        )
    console.print(table)
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = RunManifest.model_validate_json(manifest_path.read_text())
        for name, items in by_model.items():
            _print_pairs(name, {item.task_id: item for item in items}, manifest.challenge_pairs)


def _print_pairs(model: str, results: dict[str, TaskRunResult], pairs: dict[str, str]) -> None:
    def metrics(result: TaskRunResult) -> tuple[str, str]:
        if result.trials:
            flags = [t["passed"] for t in result.trials if t["passed"] is not None]
            passes = f"{sum(flags)}/{len(flags)}" if len(flags) == len(result.trials) else "n/a"
            tokens = statistics.mean(t["completion_tokens"] for t in result.trials)
            return passes, f"{tokens:.0f}"
        if not result.verification or result.verification.passed is None:
            return "n/a", "-"
        label = "TRUNC" if result.truncated else "PASS" if result.verification.passed else "FAIL"
        return label, str(result.usage.completion_tokens)

    table = Table(title=f"{model} · Paired results · Mean output tokens per trial")
    for column in ("Original", "Result", "Tokens", "Challenge", "Result", "Tokens"):
        table.add_column(column)
    for challenge, original in sorted(pairs.items()):
        if challenge in results and original in results:
            table.add_row(original, *metrics(results[original]), challenge, *metrics(results[challenge]))
    if table.row_count:
        console.print(table)


@app.command("serve")
def serve_studio(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port", "-p"),
) -> None:
    """Launch the Interactive TensorBench Studio web app."""
    import uvicorn

    console.print(f"[bold cyan]Launching TensorBench Studio[/bold cyan] at http://{host}:{port}")
    uvicorn.run("viewer.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
