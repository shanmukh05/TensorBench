<img src="docs/assets/logo.svg" alt="TensorBench" width="72">

# TensorBench

**Which small language model runs well on your hardware?** TensorBench compares local language and vision models below **50 billion total parameters** on quality, reliability and inference efficiency. Hosted models can serve as reference points.

Explore **74 public tasks across 14 suites**, including 34 generated prompts. Match inputs across models, inspect failed trials and report the runtime, quantization and hardware behind a result.

[Local model watchlist](docs/local-models.md) · [Metrics and limitations](docs/metrics.md) · [API](docs/api.md) · [Design an evaluation](docs/eval-design.md)

[Request an eval](https://github.com/shanmukh05/TensorBench/issues/new?template=eval.yml) · [Report a bug](https://github.com/shanmukh05/TensorBench/issues/new?template=bug.yml) · [Suggest an improvement](https://github.com/shanmukh05/TensorBench/issues/new?template=improvement.yml) · [Contribute](CONTRIBUTING.md)

## Two ways to use TensorBench

[**Public showcase**](https://tinkerability.com/tensorbench) lets contributors reproduce open tasks, compare outputs and inspect artifacts. All historical runs, including `frontier_v2`, belong here.

**Official leaderboard** ranks models exclusively on fresh private holdouts. Only the release label, model names and aggregate scores reach Studio. The board stays empty until an operator approves a complete cohort. [Scoring rules and release workflow](docs/leaderboard.md)

![Public showcase and private evaluation paths](docs/assets/splits.drawio.png)

## Try it without a key

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/getting-started/installation/). Review code from unfamiliar contributors before running it. Validation imports task modules.

```bash
git clone https://github.com/shanmukh05/TensorBench.git
cd TensorBench
uv sync --locked
uv run tensorbench validate --seed 17
uv run tensorbench list --tags challenge
uv run tensorbench run --models LocalQwen35_4B --tags local --seed 17 --dry-run
```

The final command shows which tasks would run, how many candidate calls they could require before retries, missing credentials and capability gaps. It makes no model requests. Use `uv run tensorbench serve --port 8651` and open the [local catalog](http://127.0.0.1:8651/catalog) to browse the prompts and rubrics.

## Run your first evaluation

Six [Ollama presets](docs/local-models.md) are included. With a matching local model installed, preview a workload sweep and try six new tasks on privacy, inference and spatial reasoning.

```bash
uv run tensorbench probe --model LocalQwen35_4B --dry-run
uv run tensorbench run --models LocalQwen35_4B --tags local --concurrency 1 --seed 17
```

For a local Ollama server, replace `my-model` with a model you have installed. For a hosted model, see the [endpoint guide](docs/providers.md). The repository includes example configurations, not model weights or access credentials.

```bash
uv run tensorbench new-model Local my-model --endpoint ollama
uv run tensorbench run --models Local --tasks log_07_event_replay --seed 17 --run-id first
uv run tensorbench summary --run first
uv run tensorbench metrics --run first
uv run tensorbench score log_07_event_replay runs/first/Local/log_07_event_replay/artifact.json --seed 17
```

The last command regrades a saved JSON answer locally. A wrong answer returns exit code 1. Repeat a run with a new ID. `harness` remains a CLI alias for `tensorbench`.

For SabiNoema1.5, check [its endpoint](models/SabiNoema1.5/config.yaml) and put `SABI_NOEMA_API_KEY` in your shell or an ignored `.env.local`. The commands below can incur charges.

```bash
uv run tensorbench check-models --models SabiNoema1.5
uv run tensorbench run --models SabiNoema1.5 --tasks log_08_robust_route --paired --seed 17 --trials 3 --max-tokens 32768
```

## How the harness works

![TensorBench architecture](docs/assets/architecture.drawio.png)

[Editable Draw.io source](docs/assets/architecture.drawio) · [Contributor workflow](docs/assets/workflow.drawio)

## Choose what to measure

| Suites | Examples |
| --- | --- |
| `local_inference`, `data_privacy`, `spatial_reasoning` | Shared cache pressure, quantization budgets, consent, disclosure control, cube inspection and drainage |
| `logic`, `math` | Conflicting witnesses, route optimization, graph symmetry, probability |
| `coding`, `agentic_tools` | SQL snapshots, concurrent queues, repository repair, reservation recovery |
| `long_context_factuality`, `writing_robustness` | Evidence revisions, abstention, multilingual corrections |
| `vision` | Chart arithmetic, diagram analysis and screenshot reconstruction |
| `creative_image`, `creative_music`, `webdev`, `gamedev` | Generated artifacts, interaction probes, visual rubrics and runtime checks |

Use `--tasks` for exact IDs, `--suites` for domains, `--tags` for any matching tag, or `--difficulty standard|hard|frontier`. Filter groups intersect. `--paired` expands matched pairs to include the original and challenge. `--trials` repeats a fixed input. Change `--seed` for another input variant.

Public-task runs are saved locally in `runs/<run>/<model>/<task>/`. Check errors, truncations and the fraction scored alongside mean scores. Studio's mixed view combines runs and is unsuitable for controlled comparisons.

## Extend or automate

- [Design and contribute an eval](docs/eval-design.md) with YAML, generated inputs or tool environments.
- [Call TensorBench from Python or HTTP](docs/api.md) and inspect the local OpenAPI schema.
- [Configure models, batch processing, teachers and judge panels](docs/providers.md).
- [Use the repository skills](AGENTS.md) to plan runs, add tasks and models, review grades or investigate failures.
- [Read the contribution workflow](CONTRIBUTING.md), [code of conduct](CODE_OF_CONDUCT.md) and [security policy](SECURITY.md).

## Optional runtimes

Use a disposable environment for generated code. Python execution requires macOS sandbox-exec or Linux bubblewrap with working user namespaces. Browser evaluation requires `uv sync --extra browser` and `uv run --extra browser playwright install chromium`. Retain `--extra browser` on subsequent uv runs that use `--browser`. Visual scores require screenshots and a vision judge. For JavaScript evaluation install Node.js. For Strudel also run `npm ci --prefix harness/evaluators/strudel_runtime`.

`uv run tensorbench docs` rebuilds the catalog. `export-static` and `publish-hf` can expose raw traces and inputs. Review the [sharing guidance](SECURITY.md) first.

## License

TensorBench is offered under [Apache-2.0](LICENSE). External models, services, third-party dependencies and separately licensed materials retain their own terms.
