---
name: tensorbench-add-eval
description: Author, extend or harden a TensorBench evaluation, prompt generator, verifier or simulated tool environment.
---

# Add a TensorBench eval

Read `docs/eval-design.md` and the nearest task. State the capability, what success looks like, and a plausible near miss. Identify the source and reuse rights. Preserve a baseline when creating a harder variant.

Use `uv run tensorbench new-eval SUITE ID` for a new task. Replace the sample prompt, answer and tag. Prefer `expected.answers` for exact JSON. Keep private keys out of candidate input. For generated tasks, use a local seeded RNG and check the reference calculation independently. For tools, track effects and allow valid alternate action sequences.

Run `validate` at two seeds, inspect rendered prompts and replay representative real answers with `score` when compatible. Report ambiguous cases and any score changes. Update a task fingerprint through its actual definition, never by editing a saved manifest.
