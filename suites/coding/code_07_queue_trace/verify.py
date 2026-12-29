from __future__ import annotations

from random import Random
from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult


def simulate(jobs, cancel, retry_first):
    pending, workers, starts, finishes = {}, {}, [], []
    now = 0
    while len(finishes) < len(jobs):
        for worker in sorted(list(workers)):
            job, end, retry = workers[worker]
            if end == now:
                del workers[worker]
                if jobs[job][3] and not retry:
                    pending[job] = (now + 2, True)
                else:
                    finishes.append([job, now, "done"])
        for job, (arrival, *_) in jobs.items():
            if arrival == now:
                pending[job] = (now, False)
        for job in sorted(cancel):
            if cancel[job] != now:
                continue
            slot = next((w for w, item in workers.items() if item[0] == job), None)
            if slot is not None:
                del workers[slot]
            elif job in pending:
                del pending[job]
            else:
                continue
            finishes.append([job, now, "cancel"])
        for worker in range(2):
            if worker in workers:
                continue
            eligible = [
                (not (retry_first and retry), -jobs[job][1], ready, job)
                for job, (ready, retry) in pending.items()
                if ready <= now
            ]
            if eligible:
                job = min(eligible)[-1]
                _, retry = pending.pop(job)
                starts.append([now, worker, job])
                workers[worker] = (job, now + jobs[job][2], retry)
        now += 1
    return starts, finishes


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 1707)
    for _ in range(500):
        jobs = {
            job: (rng.randint(0, 6), rng.randint(1, 3), rng.randint(2, 5), job in "ACF")
            for job in "ABCDEFGHI"
        }
        cancel = {job: rng.randint(7, 12) for job in rng.sample("ABCDEFGHI", 2)}
        base = simulate(jobs, cancel, False)
        changed = simulate(jobs, cancel, True)
        if base[0] != changed[0] and len(base[0]) >= 10 and any(x[2] == "cancel" for x in base[1]):
            break
    else:
        raise RuntimeError("No queue with different schedules")
    table = "\n".join(f"{j} {a} {p} {d} {int(f)}" for j, (a, p, d, f) in jobs.items())
    prompt = f"""Two nonpreemptive workers, numbered 0 and 1, are initially idle. At
each integer tick from 0 perform the following phases in order:
1. Finish attempts ending now in worker order. A start at t ends at t+duration.
   A job flagged 1 fails its first attempt and immediately enters backoff until
   ready at t_end+2. Retry once, same priority and duration, guaranteed success.
2. Register new arrivals with ready time equal to arrival.
3. Process cancellations alphabetically. Cancel waiting, running or backoff jobs
   permanently, freeing the worker immediately. Ignore already completed jobs.
4. Fill free workers in worker order from jobs with ready time <= current tick.
   Choose highest numeric priority, then earliest ready time, then smallest job letter.

job arrival priority duration fail_first
{table}
Cancellation ticks by job: {cancel}

Run again from scratch with one change: eligible retry attempts outrank
all first attempts. Apply the same original ordering within each group.
Return four arrays. starts and retry_starts record every dispatch in time
then worker order as [tick, worker_number, job_letter]. ends and retry_ends
record only terminal events in processing order as [job_letter, tick, status],
where status is "done" or "cancel". The retry_ fields describe the entire
second run. The other two fields describe the first run."""
    return prompt, {
        "expected": dict(starts=base[0], ends=base[1], retry_starts=changed[0], retry_ends=changed[1])
    }


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="code_07_queue_trace", passed=False, score=0.0, summary=f"Invalid JSON: {exc}")
    expected = (context or {}).get("expected")
    if not expected:
        _, default_ctx = build_prompt(0)
        expected = default_ctx["expected"]
    return grade_fields("code_07_queue_trace", data, expected)
