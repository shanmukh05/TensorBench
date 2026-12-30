# Endpoints, teachers and judges

## Configure a candidate or judge

```bash
uv run tensorbench new-model Local my-model --endpoint ollama
uv run tensorbench new-model Production deployment-name --endpoint azure \
  --base-url https://YOUR-RESOURCE.openai.azure.com --api-version YOUR-API-VERSION
uv run tensorbench new-model Gateway remote-model-id --endpoint compatible \
  --base-url https://gateway.example.org/v1 --key-env GATEWAY_KEY --vision --tools
```

The first argument is the local configuration name. The second is the provider's model ID or Azure deployment. Review the generated `models/<name>/config.yaml` before calling the service. Set the actual context window, supported tools and vision, sampling parameters, timeout and output budget. Presets are starting configurations. A provider may restrict model features, quotas or sampling parameters independently.

| `--endpoint` | Protocol | Credential variable |
| --- | --- | --- |
| `openai`, `responses` | Chat Completions or [Responses](https://developers.openai.com/api/docs/guides/migrate-to-responses) | `OPENAI_API_KEY` |
| `azure` | [Versioned Azure OpenAI Chat](https://github.com/openai/openai-python#microsoft-azure-openai) | `AZURE_OPENAI_API_KEY` |
| `anthropic`, `gemini` | Messages or generateContent | `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` |
| [`openrouter`](https://openrouter.ai/docs/api/reference/overview), [`groq`](https://console.groq.com/docs/openai), [`together`](https://docs.together.ai/docs/openai-api-compatibility) | Compatible chat gateway | `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `TOGETHER_API_KEY` |
| [`deepseek`](https://api-docs.deepseek.com/), `mistral` | Compatible chat gateway | `DEEPSEEK_API_KEY`, `MISTRAL_API_KEY` |
| [`ollama`](https://docs.ollama.com/openai), `vllm`, `lmstudio` | Local chat on ports 11434, 8000, 1234 | Optional `--key-env` |
| `compatible` | Chat gateway, including SGLang and LiteLLM proxies | Supply `--base-url` and optional `--key-env` |

Keep secrets in the shell or ignored files. Lookup order is shell, per-model `.env`, per-model `.env.local`, root `.env`, root `.env.local`. Use `api_key_env` in YAML. Never embed credentials in URLs, headers or `extra_body`.

`defaults.stream: false` disables Chat streaming for endpoints that reject it. `defaults.use_max_completion_tokens: true` switches the Chat token parameter. Responses requests use `store: false` and stateless text, image and function-call history. Remote conversation state and provider-native hosted tools are outside that adapter. Use `provider: custom` with [adapter_example.py](../models/_template/adapter_example.py) renamed to `adapter.py` for another protocol. Return a normalized `ModelResponse` with usage, finish reason, content and tool calls. Release persistent connections in `aclose`.

## Batch processing

```bash
uv run tensorbench run-batch --models GPT6Luna --suites logic,math \
  --run-id logic-17 --seed 17 --batch-size 8 --concurrency 2
```

This sends live requests. Review the same filters with `run --dry-run` first. Set `batch_api: openai` or `batch_api: openrouter` for compatible candidate endpoints. Set `batch_model` and `batch_max_tokens` if the remote batch route differs. Check provider eligibility. Other configurations and multi-turn work take the regular synchronous API path with bounded concurrency. Some tool and image tasks also use this path. Mixed routes can have different pricing.

- `--batch-size` limits requests per candidate job. A run uses one trial per input. `--concurrency` controls ordinary requests per model. Candidate models run sequentially.
- Repeat the exact command to resume. Keep task order, fingerprints, seed, batch size and model settings fixed. Use a new ID for legacy manifests or changed inputs. Never start two writers for one run. Job state lives under `runs/<id>/_batch_jobs/`. Verify remote job status after an ambiguous submission before retrying. There is no exactly-once delivery guarantee.
- Responses are joined by request ID because [batch outputs can arrive out of order](https://developers.openai.com/api/docs/guides/batch). `--sync-fallback` opts into retrying missing or failed **candidate items** at regular rates. Poll or submission exceptions do not trigger automatic candidate resubmission.
- Browser capture and batch judges are opt-in. `judge-batch --run logic-17 --judge Gemini4NeonJudge` uses a configured Gemini or OpenRouter batch judge. Batch judges may retry failed items synchronously. Use `judge` for panels or repeated trials. `--hf-repo` in OpenRouter batch judging explicitly enables public screenshot staging. Leave it unset for private inputs.

## Teachers and judges

```bash
uv run tensorbench teach --models GeminiFlashJudge,GeminiProJudge \
  --tasks log_07_event_replay --seed 17 --name references-17
uv run tensorbench judge --run logic-17 --judge GeminiFlashJudge,GeminiProJudge --judge-mode all
```

Teachers produce unreviewed single-turn JSON or text drafts in ignored `drafts/<name>/`. They receive the task and inputs. Drafts never become answer keys automatically. Independently solve the task and check rights before using a suggestion.

Judges evaluate candidate outputs. Use `--judge` during a run or `judge` afterward. The default mode selects tasks tagged for judging in `eval_modes`. `all` also provides feedback for objective tasks while the default verifier keeps score precedence. `--rejudge-all` replaces grades. Panel members run concurrently per trial, so account for their additional requests. Inspect individual results, failed members and the score range on the 0–10 scale. Only valid scores contribute to the mean. All-failed panels are unavailable. For visual tasks, enable browser capture during generation and supply a vision-capable judge.
