# Official leaderboard and public showcase

![Separate paths for examples and official scores](assets/splits.drawio.png)

[Edit this diagram in Draw.io](assets/splits.drawio)

## What a score means

Community tasks, historical runs including `frontier_v2`, Arena votes and public challenge pairs are for inspection and replication. They have zero weight in official rankings. Assume material that has ever been public may be in training data. Renaming, withdrawing or reseeding an exposed task cannot establish independence.

The official board covers local models below 50B total parameters on an independently authored holdout. Every model in a release receives the same generated inputs. Tasks return bounded scores in [0, 1]. Average all trials per task, then tasks per suite, then give each suite equal weight. Multiply by 100 and round once to two decimal places. Ties share rank. A malformed or truncated response earns zero. Missing grades, inconsistent inputs and execution errors block the whole release. The board replaces a complete cohort at a time. Never compare ranks from different releases as a trend.

The first protocol supports single-turn JSON tasks with deterministic grading. It cannot establish general creative, vision or agent performance. The [open showcase](../README.md) covers broader capabilities. Keep the rubric, weighting, eligibility and operator procedure public. Withholding inputs limits independent replication. Arrange confidential review and publish retired examples only after replacing the affected families.

## Operator workflow

1. Keep an owner-only directory **outside** the public checkout and any web root. Give it a `.tensorbench-private` marker and a `suites/<suite>/<id>/task.yaml` layout. Use the [task format](eval-design.md) with explicit `split: private`, unique IDs, `eval_modes: [auto]`, `artifact_type: json` and a deterministic grader. No symlinks, input images, tools or hosted graders. Use fresh variants and independently check answer keys. Review Python before loading it.
2. Use an offline host. Check the local inference daemon serves installed weights without cloud forwarding, logging or telemetry. Restrict outbound traffic. Review model names and the release label as public identifiers. Verify actual checkpoint digests, quantization, hardware, context and sampling settings. Record these privately along with the harness and pack revisions. Eligibility relies on the configured total parameter counts.
3. Predeclare the cohort, trial count, budgets and exclusions. Pilot separately for ambiguity, ceilings, floors, variance and correlated task families. Estimate uncertainty over independent families before making ranking claims. Expand small pilots before releasing. Never use the best seed, drop a weak task after seeing scores or tune on the release cohort.
4. Preview, then execute on the isolated host. The runner chooses a fresh random seed per execution and keeps it in the external manifest. Default concurrency is one. Use at least two distinct registered loopback Chat Completions presets.

```bash
export TENSORBENCH_PRIVATE_HOME="$PWD/../TensorBench-Private"
uv run tensorbench holdout --release round1 --models LocalQwen35_4B,LocalQwen35_9B
uv run tensorbench holdout --release round1 --models LocalQwen35_4B,LocalQwen35_9B --execute
uv run tensorbench release-board round1
```

5. Inspect private records in `$TENSORBENCH_PRIVATE_HOME/records/round1` under restricted access. Confirm all trials, malformed outputs, resource caps and near ties. Use a second reviewer. For an invalid run, document why and rerun the cohort under a new ID. Do not upload these files.
6. After review, stage the aggregate locally. This rechecks the completed scorecard and atomically replaces the ignored `leaderboard.json`. Move only that file to a clean public build environment. No command below publishes externally.

```bash
uv run tensorbench release-board round1 --apply
unset TENSORBENCH_PRIVATE_HOME
uv run tensorbench export-static --run frontier_v2 --out dist/round1
```

The export example assumes a reviewed public run exists. For a hosted showcase, use `--hf-repo OWNER/DATASET --hf-revision REVISION` with a reviewed public dataset. Pin the revision. Keep credentials and private mounts off the web host. The static site snapshots the aggregate at build time. Rebuild it to change or withdraw scores. Review file contents and browser network requests before deploying.

## Data contract

Studio reads `GET /api/leaderboard` or an embedded static snapshot. The only fields are `release` and `rows` with `model` and `score`. An absent or invalid scorecard returns `{"rows":[]}`. No private results, prompts, counts, seed, task names, logs or artifacts are needed by Studio. Keep write access to the deployment restricted. A locally edited scorecard or third-party fork has no independent authenticity guarantee.

Normal runs and historical manifests without a split are showcase data. Keep sensitive material out of `runs/`. Public export and upload filter on the public catalog and manifest. These checks cannot detect sensitive content pasted into a public result. The Hugging Face upload option `--private` controls dataset creation only. It cannot publish a holdout. If a leak occurs, stop releases, revoke exposed credentials, retire affected families and follow the [security policy](../SECURITY.md).
