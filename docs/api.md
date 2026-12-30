# Python and HTTP API

The read-only `GET /api/leaderboard` returns [approved aggregates](leaderboard.md). All interactive evaluation routes use public tasks only. There is no private execution or report endpoint.

## Python

Run from the project environment. `Evaluation` uses the same names and selection semantics as the CLI. The planner only reads the catalog. The evaluator contacts the configured providers.

```python
import asyncio
from harness.api import Evaluation, evaluate, plan

request = Evaluation(
    models=["SabiNoema1.5"],
    tasks=["log_08_robust_route"],
    paired=True,
    seed=17,
    trials=3,
    concurrency=2,
    max_tokens=32768,
)
print(plan(request))
# After reviewing the plan and configuring the provider, run:
# directory, results = asyncio.run(evaluate(request))
# for result in results:
#     print(result.task_id, result.final_score, result.trial_pass_rate)
```

Use `await evaluate(request)` in a notebook with a running event loop. Provide `runs_dir=Path(...)` to choose a different output root. `evaluate` returns a directory and a list of typed `TaskRunResult` objects. Inspect each status and any trial errors. An infrastructure error has no score. A truncated answer scores zero. See [the schema](../harness/models_schema.py).

For a custom model supplied at runtime, pass `ModelConfig` objects and a list of `TaskDefinition` objects to `await harness.runner.run_suite(models, tasks)`. For hybrid batches, use `await harness.batch_runner.run_hybrid_batch_suite(models, tasks, run_id="batch-a", batch_size=16)`. See [batch semantics](providers.md#batch-processing).

## Local HTTP

Start Studio on loopback. To enable the multi-task execution route, set `TENSORBENCH_API_TOKEN` in the server process environment. The CLI does not load this administrative token from model files. Use a separate random secret, never a provider key.

```bash
export TENSORBENCH_API_TOKEN="$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')"
uv run tensorbench serve --host 127.0.0.1 --port 8651
```

Use [Swagger UI](http://127.0.0.1:8651/docs) or the [OpenAPI schema](http://127.0.0.1:8651/openapi.json). In a client shell with the same token, first preview the request.

```bash
url=http://127.0.0.1:8651/api/evaluations
body='{"models":["SabiNoema1.5"],"tasks":["log_07_event_replay"],"seed":17,"run_id":"demo-17"}'
curl -sS -H 'Content-Type: application/json' -d "$body" "$url/plan"
```

After checking the plan, send the execution request. It waits for completion and may incur charges. For long evaluations use the CLI or Python API. If a connection drops, check the run directory before starting another request.

```bash
curl -sS -H "Authorization: Bearer $TENSORBENCH_API_TOKEN" \
  -H 'Content-Type: application/json' -d "$body" "$url"
curl -sS http://127.0.0.1:8651/api/runs/demo-17
```

| Route | Behavior |
| --- | --- |
| `GET /api/overview` | Catalog, model capabilities, key presence and runs |
| `POST /api/evaluations/plan` | Selection and preflight without execution |
| `POST /api/evaluations` | Explicit models and task filter required. Returns 201 with run ID and per-task status and scores, 403 for disabled or missing authorization, 409 on ID reuse, 422 for invalid selection |
| `GET /api/runs/{run_id}` | Detailed records including potentially sensitive content |

The execution route accepts names registered on the server. Credentials, arbitrary endpoints and code are outside the request schema. The trial call bound excludes judge calls, provider retries and tool executions. Studio also has local interactive controls and private data routes. Keep it on a trusted machine. [Read the security policy](../SECURITY.md).

## Files and compatibility

The source checkout uses its own `models/`, `suites/` and `runs/`. The wheel reads bundled definitions and uses the working directory for additions and outputs. Set `TENSORBENCH_HOME` before starting the process to choose another workspace. Use distinct names for additions. An existing `runs/<id>` is never overwritten by a regular evaluation. Rejudging updates saved results in place. Archive evidence before rejudging if you need both versions.

## Performance records

Each new trial can include a deployment `profile` and nullable `metrics`. Read all trial records for distributions. Use `from harness.metrics import report` and call `report(directory)` for the same matched score and telemetry report as the CLI. See the [metric definitions and workload sweep](metrics.md).
