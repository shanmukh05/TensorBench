"""Candidate-only telemetry. A missing observation is distinct from a measured zero."""

import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from harness.models_schema import TaskRunResult


def capture(result: TaskRunResult, profile, *, batch=False, first_answer=None, complete_usage=True):
    result.profile = profile
    usage = result.usage
    seconds = result.latency_seconds if not batch and result.latency_seconds > 0 else None
    complete_usage = complete_usage and bool(usage.prompt_tokens and usage.completion_tokens)
    cost = None
    if (
        complete_usage
        and profile.input_usd_per_million is not None
        and profile.output_usd_per_million is not None
    ):
        cost = (
            usage.prompt_tokens * profile.input_usd_per_million
            + usage.completion_tokens * profile.output_usd_per_million
        ) / 1_000_000
    tps = usage.completion_tokens / seconds if seconds and complete_usage else None
    result.tokens_per_second = tps
    result.metrics = {
        "ttft_ms": result.ttft_seconds * 1000 if result.ttft_seconds is not None else None,
        "first_answer_ms": first_answer * 1000 if first_answer is not None else None,
        "output_tps": tps,
        "end_to_end_seconds": seconds,
        "cost_usd": cost,
        "energy_wh": usage.energy_wh,
        "peak_memory_gib": usage.peak_memory_gib,
        "cached_input_fraction": usage.cached_input_tokens / usage.prompt_tokens
        if usage.prompt_tokens and usage.cached_input_tokens is not None
        else None,
        "tool_calls": sum(len(t.tool_calls) for t in result.turns),
        "input_tokens": usage.prompt_tokens if complete_usage else None,
        "output_tokens": usage.completion_tokens if complete_usage else None,
        "reasoning_tokens": usage.reasoning_tokens if complete_usage and usage.reasoning_tokens else None,
    }


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {"n": 0}

    def percentile(p):
        index = (len(ordered) - 1) * p
        low = math.floor(index)
        return ordered[low] + (ordered[math.ceil(index)] - ordered[low]) * (index - low)

    return {"n": len(values), "mean": mean(values), "p50": percentile(0.5), "p95": percentile(0.95)}


def report(directory: Path):
    groups = defaultdict(dict)
    for file in sorted(directory.glob("*/*/result.json")):
        item = TaskRunResult.model_validate_json(file.read_text())
        groups[item.model_name][item.task_id] = item
    if not groups:
        raise ValueError("No saved results")
    common = set.intersection(
        *[{k for k, v in items.items() if v.final_score is not None} for items in groups.values()]
    )
    models = {}
    for name, items in groups.items():
        attempts = [a for item in items.values() for a in item.attempts()]
        passed = [a["passed"] for a in attempts if a.get("passed") is not None]
        metrics = defaultdict(list)
        for a in attempts:
            if a["status"] != "completed":
                continue
            measurements = a.get("metrics") or {"output_tokens": a.get("completion_tokens") or None}
            for key, value in measurements.items():
                if value is not None:
                    metrics[key].append(value)
        suites = defaultdict(list)
        for tid in sorted(common):
            item = items[tid]
            suites[item.suite].append(item.final_score)
        models[name] = {
            "tasks": len(items),
            "trials": len(attempts),
            "scored_tasks": sum(t.final_score is not None for t in items.values()),
            "trial_error_rate": mean(a["status"] == "error" for a in attempts),
            "truncation_rate": mean(a["truncated"] for a in attempts),
            "auto_pass_rate": mean(passed) if passed else None,
            "auto_trials": len(passed),
            "matched_task_mean": mean(items[k].final_score for k in common) if common else None,
            "matched_suite_macro_mean": mean(mean(v) for v in suites.values()) if suites else None,
            "matched_suites": {k: mean(v) for k, v in suites.items()},
            "completed_trial_metrics": {key: distribution(v) for key, v in metrics.items()},
        }
    return {"run": directory.name, "matched_scored_tasks": sorted(common), "models": models}
