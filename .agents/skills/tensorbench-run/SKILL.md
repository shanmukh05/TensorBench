---
name: tensorbench-run
description: Plan or execute a TensorBench comparison, seeded run, repeated trial or resumable batch.
---

# Run TensorBench

Resolve explicit model names and task IDs with `uv run tensorbench list`. Read `docs/providers.md` for batch routing. Use `uv run tensorbench run --models NAME --tasks ID --dry-run` with the requested seed, trials, tags and judges. Report incompatible tasks and missing credentials without revealing environment values. Account for panel calls and retries separately.

Use the approved models, limits and scope. Use fresh run IDs. Resume only a matching hybrid batch after checking saved job state and remote status. Keep screenshot staging, paid fallback and publication off unless requested. Stop on unexpected charges or repeated provider errors.

Use `summary --run ID`. Report sample counts, coverage, pass@k, pass^k, tokens, errors and truncations. Distinguish fixed-input trials from new seeds. Link saved results without pasting private traces.
