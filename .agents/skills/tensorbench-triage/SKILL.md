---
name: tensorbench-triage
description: Investigate TensorBench evaluation failures, suspected grader bugs, regressions or disputed scores.
---

# Triage TensorBench failures

Check `summary --run ID` and inspect the manifest and affected trial, including seed, task fingerprint, budget, finish reason, provider errors and verifier summary. Use only relevant fields. Avoid printing hidden reasoning, keys or entire prompts. Never execute a saved candidate artifact directly.

For single-turn JSON use `uv run tensorbench score ID ANSWER --seed N` against the matching task revision. Compare the outcome with an independent reading of the prompt. Separate endpoint errors, truncation, extraction, ambiguity, scoring and genuine mistakes. Use the matching trial rather than assuming the displayed example reflects every attempt.

Provide a minimal sanitized reproduction, expected and actual result, and impact on comparability. For security issues follow `SECURITY.md`. Do not file, upload, rejudge or rerun externally without scope to do so.
