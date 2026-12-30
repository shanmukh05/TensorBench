---
name: tensorbench-add-model
description: Register a candidate, teacher or judge endpoint in TensorBench or implement a custom provider adapter.
---

# Connect a TensorBench model

Check `docs/providers.md` and `harness/endpoints.py`. Confirm protocol, endpoint host, deployment ID, quota, tools, context and image support. Use `uv run tensorbench new-model NAME MODEL --endpoint PRESET`. Supply only the key variable name. Use a distinct environment variable for each trusted gateway.

Use `models/_template/adapter_example.py` only for unsupported protocols. Normalize token usage, truncation, tool IDs and errors, and close persistent clients. Keep the secret out of config, errors and logs.

Run `validate` and `run --dry-run` first. For authorized live checks target only the new name with `check-models --models NAME` and then a small compatible task. State which protocol features were exercised.
