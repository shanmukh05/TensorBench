# What TensorBench measures

These diagnostic metrics apply to public showcase runs. See the [official scoring rule](leaderboard.md) for private cohorts.

A local benchmark needs two answers. Can this model solve my tasks, and how well does this particular build run on my machine? Report them together with the model digest, runtime version, quantization, hardware, operating system, power mode, context size, concurrency, seed and token cap. Compare checkpoints under 50B **total** parameters in the primary cohort. Report active parameters separately for sparse models. Keep unknown sizes and larger references visible in separate comparisons.

## Metric audit

[Artificial Analysis](https://artificialanalysis.ai/) compares task quality, time, price and token consumption. Its [performance methodology](https://artificialanalysis.ai/methodology/performance-benchmarking) also distinguishes first output from first answer, measures different prompt lengths and includes startup in output rate. Its [small-model methodology](https://artificialanalysis.ai/methodology/mobile-device-benchmark-set) considers memory for both weights and context. TensorBench uses its own tasks and workloads. Scores are on different scales.

| Dimension | TensorBench measurement | Limits |
| --- | --- | --- |
| Quality and capability | Mean over shared scored tasks, per-suite scores, equal-weight mean of suite means, exact passes and partial credit | A task average weights larger suites more. Report matched IDs and coverage. No replicated external index. |
| Reliability | Trial error and truncation fractions, pass@k, pass^k, pass rate and score spread | Trial errors can include verifier or local setup failures. They are different from provider uptime. |
| Time to first token | Milliseconds to first observed content, reasoning or tool delta on the first streaming Chat call | Missing for buffered responses and batch jobs. |
| Time to first answer | Milliseconds to first non-whitespace answer text on the first streaming Chat call | Excludes separate reasoning deltas. Unknown for inline thinking tags and tool-only first calls. |
| Output speed | Total provider output tokens including reported reasoning divided by total candidate request seconds | Includes time to first token. Excludes tool execution, judging and rendering. No timing inference from batch turnaround. |
| Efficiency | Input, output and reported reasoning tokens, tool calls, input cache fraction, inference time and estimated USD per trial | Cached fraction uses all reported prompt tokens as denominator. Providers may omit counts. No estimate from character length. |
| Serving under load | Probe sweeps report per-request distributions, requests/s, aggregate tokens/s, errors and truncations | Synthetic local workload. No geographically distributed monitoring, sustained uptime history or guaranteed saturation. |
| Hardware | Deployment profile, optional peak memory in GiB and energy in Wh | Requires instrumented serving. No automatic device polling or remote hardware guesses. |
| Context | Declared runtime window, observed inputs, seeded long-context tasks and configurable probe lengths | Declared capacity does not establish effective recall at that length. |
| Openness and risk | [Checkpoint inventory](local-models.md), licensing notes, privacy and factuality tasks | No composite openness, safety or security ranking. Domain-specific evaluation remains necessary. |

## Compare a run

```bash
uv run tensorbench metrics --run first
```

The JSON report compares quality on the intersection of tasks with a score for every model in one run. An absent grade stays missing. An empty intersection produces null means. For timing and usage it covers each model's completed attempts, including truncated responses, with a separate sample count, mean, median and p95 for each available field. Percentiles use linear interpolation. A repeated task contributes one mean quality score and multiple telemetry samples. Do not compare timing if the workloads differ. Raw historical latency and token fields are preserved, but the report does not infer new streaming observations from older records.

For publication, include the exact commit, unresolved errors, failed judges, and denominators. Keep results across independent seeds. Compare differences on paired tasks, and use uncertainty intervals across independent tasks or task families where the sample permits. Never infer statistical significance from overlapping percentile charts. Audit near ties manually. Require human review of teacher-generated keys.

## Measure a deployment

Add actual values under `profile` in the model configuration. The numbers below illustrate the schema, not a measured deployment or price.

```yaml
profile:
  runtime: llama.cpp
  hardware: "Example desktop, 32 GiB unified memory"
  quantization: Q4_K_M
  parameters_b: 8
  input_usd_per_million: 0.20
  output_usd_per_million: 0.80
```

Omit prices for unpriced local deployments. Estimates multiply token counts by the two configured rates, without cache, batch, tier or other discounts. They exclude judge charges, tool fees, electricity and amortization. Use the actual route's rates and separate configurations for different tariffs. Missing prices or incomplete usage suppress the estimate.

An instrumented Chat Completions server may include `peak_memory_gib` and `energy_wh` in its final usage object. Custom adapters can populate these fields in `TokenUsage`. Record whether memory is process RSS, accelerator memory or unified allocation, and whether power includes the host. Per trial, TensorBench takes the maximum per-call peak and sums energy across calls, requiring all turns to report. A multi-trial chart displays observations across attempts. Keep hardware and measurement boundaries consistent. Whole-machine energy under concurrent load cannot be assigned to each simultaneous request without an allocation method.

## Sweep input size and load

```bash
uv run tensorbench probe --model LocalQwen35_4B --rows 64,512 --concurrency 1,2 --repeats 4 --max-tokens 256 --dry-run
```

Remove `--dry-run` to send up to 16 candidate requests before retries. The command prints JSON and does not add synthetic tasks to a quality leaderboard. Each row count selects a deterministic table workload. Compare actual input tokens across tokenizers. The same seeded prompts repeat across concurrency levels, so cache state and warm-up order can affect results. The command submits waves of at most the selected width, stops a workload after a wholly failed wave, and exits nonzero on errors. Throughput includes client scheduling between waves. Run once after loading the model and separately from a cold start. Increase repetitions for tail measurements. Four samples only establish that the path works.

Start with concurrency one, close background jobs and check for swapping. For a memory-constrained comparison, vary quantization while holding model, input, output budget and runtime fixed. Then change context size, then concurrency. Keep the raw reports even when a model fails to fit.
