---
name: tensorbench-grade
description: Generate TensorBench teacher drafts, review judge disagreement or regrade saved outputs.
---

# Review TensorBench grades

Read `docs/providers.md`. Distinguish ungraded teacher drafts from scoring existing responses. Use `teach --models NAMES --tasks IDS --name NAME` only on authorized single-turn text or JSON inputs. Independently verify drafts and never copy them automatically into keys.

Before regrading, check the manifest, task version, visual evidence and existing grades. Judge only the intended run. Use `judge --run ID --judge NAMES` for panels or multiple trials. Rejudging all overwrites grades. Preserve previous evidence when comparison is needed. Avoid public image staging without explicit approval.

Inspect panel_results, score_range, failed judges, rubric evidence and human judgments. Disclose missing evidence, partial panels and shared candidate and judge families. Keep grader failures separate from candidate failures.
