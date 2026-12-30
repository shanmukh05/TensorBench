# Contributing to TensorBench

All pull requests contribute to the [public showcase](docs/leaderboard.md). Never post holdout examples, seeds, task IDs, output, logs or screenshots in issues or pull requests. Report suspected exposure privately.

We welcome small fixes, documentation improvements, provider adapters and new evaluations. Review our [code of conduct](CODE_OF_CONDUCT.md) and report sensitive issues through [SECURITY.md](SECURITY.md).

## From idea to pull request

![How to propose, validate and release an evaluation](docs/assets/workflow.drawio.png)

[Edit the workflow in Draw.io](docs/assets/workflow.drawio). A new domain needs only a directory of tasks. Keep a short, stable suite ID and supply a title and description in `SUITE_METADATA` for richer catalog labels. New tasks should make a decision about local deployment easier to reach. Explain what the model must infer, which resources matter and how a smaller model could earn partial credit.

1. Search [open issues](https://github.com/shanmukh05/TensorBench/issues). For a new benchmark, include a public example, correct answer, credible near miss and scoring rule in an [eval request](https://github.com/shanmukh05/TensorBench/issues/new?template=eval.yml). Small fixes can go straight to a pull request.
2. Fork the repo, create a focused branch from `main` and run `uv sync --locked`. Use `uv run --extra browser` when exercising rendering. Never give credentials to unfamiliar branches or adapters.
3. Reproduce the issue first. For grading bugs, save the smallest sanitized answer and the exact task ID and seed. For provider bugs, include the protocol and response shape without headers or private data.
4. Change the smallest responsible module. Preserve existing task IDs, historical result loading and CLI compatibility where possible. Explain intentional changes to scores, cost, API behavior or saved formats.
5. Run the offline checks and a relevant manual or end-to-end smoke run. Include observed outcomes in the PR. Paid calls are not required.
6. Update the relevant guide or CLI help. If inventory or catalog rendering changed, regenerate `docs/testsuite_catalog.html` from a checkout without private model configurations.
7. Check `git diff --check` and `git status --short`. Submit a pull request with the evidence requested by the template.

```bash
uvx ruff@0.14.10 check harness scripts suites viewer
uv run --locked tensorbench validate --seed 17
uv run --locked tensorbench validate --seed 29
uv run --locked tensorbench run --models SabiNoema1.5 --paired --dry-run
uv build --wheel
```

## Where changes belong

| Change | Start here |
| --- | --- |
| Prompt, verifier, tools or input assets | [Eval author guide](docs/eval-design.md) and `suites/<suite>/<id>/` |
| Model or judge | [Endpoint guide](docs/providers.md), `models/_template/` and `harness/providers/` |
| Selection and public entry points | `harness/api.py`, `harness/cli.py`, `viewer/server.py` |
| Discovery, contracts and inputs | `harness/registry.py`, `harness/models_schema.py`, `harness/tasks.py` |
| Live and batch execution | `harness/runner.py`, `harness/batch_runner.py`, `harness/batch_state.py`, `harness/batch_transport.py` |
| Grading and judge behavior | `harness/evaluators/` and `harness/batch_judges.py` |
| Studio and generated catalog | `viewer/static/index.html` and `scripts/generate_docs.py` |

Keep I/O at adapter boundaries, use typed public interfaces, bound concurrent work and make paid retries explicit. Preserve provider errors separately from model mistakes. Do not put provider-specific behavior in task definitions or read an answer key from candidate-facing code.

## Evidence and rights

Use original examples or redistributable sources. Include origin, license, attribution, modifications and known contamination risks in the PR. Keep private prompts, credentials, raw traces and third-party data with unclear rights out of the repository. Describe disagreements between humans, automated graders and teacher suggestions. By submitting a contribution, you agree to provide it under [Apache-2.0](LICENSE).
