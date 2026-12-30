"""Run a controlled workload sweep independently of scored tasks."""

import asyncio
import json
import random
import time

import typer

from harness.metrics import distribution
from harness.providers import build_provider
from harness.registry import resolve_model


def _prompt(rows: int, seed: int) -> str:
    rng = random.Random(seed)
    data = "\n".join(f"{i},{rng.randrange(1000, 9999)},{rng.randrange(10, 99)}" for i in range(rows))
    return f"Report {seed}. Rows contain id, sales, returns.\n{data}\nList the ten IDs with highest sales minus returns, with each net value."


async def _sweep(config, lengths, workers, repeats, tokens, seed):
    provider = build_provider(config)
    results = []
    try:
        for length in lengths:
            for width in workers:
                samples = []

                async def worker(i):
                    prompt = _prompt(length, seed + i)
                    return await provider.generate([{"role": "user", "content": prompt}], max_tokens=tokens)

                start = time.perf_counter()
                for offset in range(0, repeats, width):
                    chunk = await asyncio.gather(
                        *(worker(i) for i in range(offset, min(repeats, offset + width)))
                    )
                    samples.extend(chunk)
                    if all(item.error for item in chunk):
                        break
                wall = time.perf_counter() - start
                ok = [
                    s for s in samples if not s.error and (s.content.strip() or s.finish_reason == "length")
                ]
                outputs = [s.usage.completion_tokens for s in ok if s.usage.completion_tokens]
                results.append(
                    {
                        "rows": length,
                        "concurrency": width,
                        "attempted": len(samples),
                        "errors": len(samples) - len(ok),
                        "truncations": sum(
                            s.finish_reason in ("length", "max_tokens", "max_output_tokens") for s in ok
                        ),
                        "requests_per_second": len(ok) / wall,
                        "aggregate_output_tps": sum(outputs) / wall
                        if outputs and len(outputs) == len(ok)
                        else None,
                        "input_tokens": distribution(
                            [s.usage.prompt_tokens for s in ok if s.usage.prompt_tokens]
                        ),
                        "output_tokens": distribution(outputs),
                        "ttft_ms": distribution(
                            [s.ttft_seconds * 1000 for s in ok if s.ttft_seconds is not None]
                        ),
                        "first_answer_ms": distribution(
                            [s.first_answer_seconds * 1000 for s in ok if s.first_answer_seconds is not None]
                        ),
                        "end_to_end_seconds": distribution(
                            [s.latency_seconds for s in ok if s.latency_seconds]
                        ),
                        "output_tps": distribution(
                            [
                                s.usage.completion_tokens / s.latency_seconds
                                for s in ok
                                if s.latency_seconds and s.usage.completion_tokens
                            ]
                        ),
                    }
                )
                if not ok:
                    return results
    finally:
        await provider.aclose()
    return results


def probe(
    model: str = typer.Option(...),
    rows: str = "64,512",
    concurrency: str = "1,2",
    repeats: int = typer.Option(4, min=1),
    max_tokens: int = typer.Option(256, min=1),
    seed: int = 17,
    dry_run: bool = False,
):
    """Measure a model across synthetic input sizes and concurrency levels. Makes live calls unless --dry-run."""
    try:
        config = resolve_model(model)
        lengths = [int(n) for n in rows.split(",")]
        workers = [int(n) for n in concurrency.split(",")]
        if min(lengths) < 10 or max(lengths) > 100000 or min(workers) < 1 or max(workers) > repeats:
            raise ValueError("Choose 10–100000 rows and concurrency between 1 and repeats")
    except (KeyError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    report = {
        "model": config.name,
        "model_id": config.model,
        "profile": config.profile.model_dump(),
        "seed": seed,
        "max_tokens": max_tokens,
        "rows": lengths,
        "concurrency": workers,
        "requests_before_retries": len(lengths) * len(workers) * repeats,
    }
    if not dry_run:
        report["workloads"] = asyncio.run(_sweep(config, lengths, workers, repeats, max_tokens, seed))
    typer.echo(json.dumps(report, indent=2))
    if any(w["errors"] for w in report.get("workloads", [])):
        raise typer.Exit(1)
