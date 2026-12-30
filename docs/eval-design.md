# Designing an evaluation

Start with one decision the score should inform. For example, can a model recover from a stale quote without reserving twice? Write the observable success condition and one failure that sounds convincing. Check nearby tasks with `uv run tensorbench list` before adding another.

## Add a task in YAML

```bash
uv run tensorbench new-eval logistics shipment_delta
uv run tensorbench validate --seed 17
uv run tensorbench run --models SabiNoema1.5 --tasks shipment_delta --dry-run
```

Edit `suites/logistics/shipment_delta/task.yaml`. Replace the generated example, including its tag. IDs must be unique across suites and match the directory. New suite names are discovered automatically.

```yaml
id: shipment_delta
suite: logistics
title: Count confirmed shipments after a correction
difficulty: standard
artifact_type: json
eval_modes: [auto]
tags: [state-tracking]
system_prompt: Return one JSON object containing only the requested fields.
prompt: >
  Start with 11 crates. A dispatch of 4 was confirmed, then corrected to 3.
  A proposed return of 2 has not been approved. Give the integer fields
  remaining and dispatched after applying the correction.
expected:
  answers:
    remaining: 8
    dispatched: 3
```

For a local replay, save a candidate JSON response and run `uv run tensorbench score shipment_delta answer.json`. The verifier compares values and types, including nested objects. Lists are ordered. Extra fields reduce credit. Full pass requires all fields and no extras. Define rounding, ordering, ambiguity, abstention and ties explicitly. Use a custom verifier for multiple valid outputs.

## Beyond fixed answers

- For seeded inputs, set `prompt_generator: build_prompt` and implement `build_prompt(seed=0)` in `verify.py`. Use a local `random.Random(seed)` and return `(prompt, {"expected": answers})`. The runner gives the context to the verifier. Keep solutions out of the prompt and tools. [Temporal SQL](../suites/coding/code_06_temporal_sql/verify.py) computes its key from a fixed reference query.
- For custom grading, define `verify(*, task, raw_content, artifact, turns, context)` and return a `VerificationResult` with a finite score in [0, 1], a pass flag, short summary and diagnostic details. Keep untrusted answers as data. Use the isolated execution helper where code must run.
- For tools, define `tools_schema`, `multi_turn: true` and a finite `max_turns`. Initialize fresh state per trial in `init_tool_env(seed=0)`, handle calls in `execute_tool(name, args, state)` and inspect `context["env_state"]`. Verify durable effects. Permit harmless alternate reads when the prompt allows them. See [reservation recovery](../suites/agentic_tools/agt_06_reservation_recovery/verify.py).
- For images, use task-local `input_images`. For rendered UI, include `render` and `judge` in `eval_modes` and describe visible criteria in `rubric`. For paired variants, set `challenge_of` to a non-challenge task in the same suite and add `challenge` to the tags.
- The default score prefers deterministic verification. For mixed text tasks, `score_policy: multiply` scales the verifier by the judge, while `mean` averages them. Both retain zero on failed zero-credit verification and use the available verifier score when no judge is available. Rendered artifacts require visual evidence. Strudel keeps its dedicated runtime checks and blended score.

## Calibrate and report

1. Hand-solve representative inputs. Check the answer generator independently and inspect a near miss, an alternative valid form and an invalid format. Confirm generated instances are solvable and meaningfully different across seeds. Validation checks generator repeatability at a seed, not the truth of the answer key.
2. Start with an inexpensive single task. Use fixed seeds for comparisons, fresh held-out inputs for generalization and several trials per input for reliability. Public seeds are reproducible and can be memorized. Keep confidential holdouts separate from public examples.
3. Inspect failures, truncations, missing grades, provider errors and ambiguous instructions. Compare judge scores with human reviews of strong, weak and borderline answers. Review high disagreement and any shared candidate/judge family. Teacher drafts require independent confirmation.
4. Record commit, task and model fingerprints, model deployment, provider, seed, trials, generation settings, per-call cap, tools, judges and hardware or service limits. Compare like-for-like scored tasks. Report coverage, partial scores, full passes, latency and output tokens. Do not silently pool different rubrics or partial runs.

For a task repeated k times, `pass@k` records at least one success, `pass^k` records success every time, and `trial_pass_rate` records the fraction successful. These are observed outcomes for the sampled trials. Aggregates require complete grades. Studio displays the best example for inspection while the complete trial mean determines the score. At small sample sizes, report counts and uncertainty rather than a leaderboard claim.

## Design references

The separation of task inputs and graders follows [Inspect tasks](https://inspect.aisi.org.uk/tasks.html). The YAML-first path draws on [EleutherAI's task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md). For repeated-trial metrics and outcome-based agent grading, see [Anthropic's evaluation guide](https://www.anthropic.com/research/demystifying-evals-for-ai-agents). For calibrating graders against human feedback, see [OpenAI's evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices).

## Extending into new domains

Start with a field-specific failure and an independent reference method. A budget-constrained solution may be correct even if its implementation differs from the reference. Use grouped error labels, calibrated partial credit and fresh seeds. Record the minimum context and tool capabilities. Avoid requiring internet access for tasks designed to run offline.

- [Paged cache](../suites/local_inference/loc_01_paged_cache/) models limited capacity. Its score measures reasoning about a cache. Use [telemetry](metrics.md) to measure actual runtime behavior.
- [Disclosure control](../suites/data_privacy/prv_02_suppression/) uses synthetic counts and a constrained optimization problem.
- [Drainage](../suites/spatial_reasoning/spa_02_drainage/) checks spatial connectivity against a computed terrain solution.

![Review flow](assets/workflow.drawio.png)
