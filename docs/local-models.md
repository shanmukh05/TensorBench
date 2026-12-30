# Local model watchlist

**129 candidate checkpoints below 50 billion total parameters.** Snapshot of publisher metadata on 30 December 2026. The shortlist reflects research priorities. No performance ranking is implied. This is a curated list of public checkpoints, including some with gated access. Community merges, adapters, every quantization and proprietary APIs fall outside this inventory.

## Start with six reproducible local routes

These [Ollama](https://docs.ollama.com/openai) profiles target a server on localhost port 11434. Choose one that fits. Installing TensorBench does not download weights. The names link to local configuration files and the tags link to the runtime registry.

| TensorBench name | Runtime tag | Why run it |
| --- | --- | --- |
| [LocalQwen35_4B](../models/LocalQwen35_4B/config.yaml) | [qwen3.5:4b](https://ollama.com/library/qwen3.5:4b) | Small multimodal baseline for limited memory |
| [LocalQwen35_9B](../models/LocalQwen35_9B/config.yaml) | [qwen3.5:9b](https://ollama.com/library/qwen3.5:9b) | Matched-family scaling against 4B |
| [LocalGemma4_12B](../models/LocalGemma4_12B/config.yaml) | [gemma4:12b](https://ollama.com/library/gemma4:12b) | Cross-family comparison against 9B |
| [LocalGPTOSS_20B](../models/LocalGPTOSS_20B/config.yaml) | [gpt-oss:20b](https://ollama.com/library/gpt-oss:20b) | Sparse reasoning under fixed token caps |
| [LocalGemma4_26B](../models/LocalGemma4_26B/config.yaml) | [gemma4:26b](https://ollama.com/library/gemma4:26b) | Compare sparse and dense inference within Gemma |
| [LocalQwen38_27B](../models/LocalQwen38_27B/config.yaml) | [qwen3.8:27b](https://ollama.com/library/qwen3.8:27b) | Compare with SabiNoema1.5 on agent recovery |

Configure the [server context](https://docs.ollama.com/context-length) before starting Ollama. These profiles assume 32,768 tokens of total runtime context and an 8,192-token output cap. Adjust both to fit available memory. Reserve room for input, vision tokens and tool history. A profile declares the expected runtime limit. Set the actual limit on the server.

```bash
# In one terminal, if Ollama is not already running
OLLAMA_CONTEXT_LENGTH=32768 ollama serve

# In a second terminal
ollama pull qwen3.5:4b
ollama show qwen3.5:4b
uv run tensorbench run --models LocalQwen35_4B --tasks log_07_event_replay --seed 17 --dry-run
uv run tensorbench run --models LocalQwen35_4B --tasks log_07_event_replay --seed 17 --concurrency 1
```

Verify the [installed digest](https://docs.ollama.com/api/tags), quantization, context and [capabilities](https://docs.ollama.com/api/show) on the target machine. Tags and runtime features change. Run a tiny tool and image request before enabling those suites. The included configs are planning presets, with no hardware performance claims. To keep prompts local, avoid remote judges, teachers and public exports. Browser tasks can load external resources. For another runtime, see [endpoint configuration](providers.md).

## Comparison plan

1. **Start small.** Run LFM3 1.7B, Gemma 4 E2B, Qwen 3.5 4B and Granite 4.2 8B against the same structured tasks. Record accuracy, time to first token and peak memory. A model that fits with a short prompt can still run out of memory on a long one.
2. **Measure scaling.** Hold the machine, runtime, context, quantization family, sampling policy, seed and output budget fixed. Compare Qwen 3.5 4B and 9B, then Gemma 4 12B and 26B. Keep warm and cold runs separate. For a first approximation, weight storage in GiB is parameter count × bits per weight ÷ 8 ÷ 2³⁰. Scales, higher-precision layers, KV cache and runtime allocations add overhead.
3. **Stress reasoning and agents.** Compare GPT-OSS 20B, SabiNoema 1.5, Qwen 3.8 27B, Inkling 2 Mini, Muse Glimmer 1.5, Nemotron Nano Omni and Qwen 3.6 35B. Use matched task coverage and both latency and output budgets. Recurrent depth or sparse routing can change work per token even when model sizes are similar. Separate local and hosted results. Existing hosted profiles are comparison references.
4. **Rotate specialists.** Select code, grounding, translation or action tasks suited to the model's input and output contract. Do not average missing modalities into a zero score. For entries marked ¹, validate an appropriate task and runtime adapter before scoring. Keep these tracks separate from general chat.

## How to read the inventory

**Bold rows** are first-pass priorities. Every name links to the publisher's model card. Sizes are rounded estimates from the Hugging Face Hub model API's `safetensors.total` at the revision shown, e.g. [Qwen 3.8 metadata](https://huggingface.co/api/models/Qwen/Qwen3.8-27B). Revision prefixes identify the upstream snapshot. Record the local quantized build separately. Tensor counts can include auxiliary heads and encoders, and packed tensors can distort totals. Check the publisher's architecture description in borderline cases. Probe suggestions are editorial.

- The cutoff uses the entire checkpoint, including inactive experts. [GPT-OSS 20B](https://huggingface.co/openai/gpt-oss-20b) has about 21B total and 3.6B active. [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) includes about 5.1B with embeddings.
- [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) adds 20B n-gram embedding and 2B multi-token prediction parameters to its 35B core. Its full checkpoint is roughly 57B. [Mistral Small 4](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) is about 119B. Both remain outside the primary cohort even when quantized.
- License tags and gate flags are publisher metadata. “Custom” means the Hub reports `other`. Review each card and upstream licenses before deployment, publication or redistribution. CC BY-NC entries have noncommercial restrictions. TensorBench's license covers its own contributions.

For additions, include a publisher link, revision, total count, license, deployment recipe and a falsifiable comparison question. Include active count separately if relevant. Avoid counting fine-tune formats or runtime tags as independent architectures.

## Edge candidates

33 checkpoints under 4B.

| Checkpoint | Total B ≈ | First probe | License tag | Revision |
| --- | ---: | --- | --- | --- |
| [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it) | 0.27 | Edge instruction following | gemma · gated | `ac82b4e` |
| [google/functiongemma-270m-it](https://huggingface.co/google/functiongemma-270m-it) | 0.27 | Action selection¹ | gemma · gated | `39eccb0` |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 0.75 | Edge instruction following | apache-2.0 | `c1899de` |
| [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 0.87 | Text and charts | apache-2.0 | `2fc0636` |
| [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it) | 1.00 | Edge instruction following | gemma · gated | `dcc83ea` |
| [openbmb/MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B) | 1.08 | Edge instruction following | apache-2.0 | `ac83f81` |
| [LiquidAI/LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) | 1.17 | Edge instruction following | Custom | `b9d816a` |
| [LiquidAI/LFM2.5-1.2B-Thinking](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking) | 1.17 | Reasoning budgets | Custom | `fa4681e` |
| [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | 1.24 | Edge instruction following | llama3.2 · gated | `9213176` |
| [LGAI-EXAONE/EXAONE-4.0-1.2B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B) | 1.28 | Edge instruction following | Custom | `3abf281` |
| [openbmb/MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6) | 1.30 | Chart grounding | apache-2.0 | `97328f3` |
| [HuggingFaceTB/SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | 1.71 | Edge instruction following | apache-2.0 | `31b70e2` |
| **[LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B)** | 1.73 | Edge instruction following | Custom | `f72dfe9` |
| [deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) | 1.78 | Reasoning budgets | mit | `ad9f0ae` |
| [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) | 1.92 | Chart grounding | Custom | `f0d0e1d` |
| [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 2.03 | Edge instruction following | apache-2.0 | `70d244c` |
| [LiquidAI/LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) | 2.17 | Chart grounding | Custom | `481be81` |
| [HuggingFaceTB/SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct) | 2.25 | Chart grounding | apache-2.0 | `be92141` |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 2.27 | Text and charts | apache-2.0 | `15852e8` |
| [microsoft/Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B) | 2.29 | Edge instruction following | mit | `f0323e1` |
| [CohereLabs/North-Micro-Vision-Instruct](https://huggingface.co/CohereLabs/North-Micro-Vision-Instruct) | 2.48 | Chart grounding | apache-2.0 | `fa548d9` |
| [LiquidAI/LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B) | 2.70 | Edge instruction following | Custom | `3048f29` |
| [apple/OpenELM-3B-Instruct](https://huggingface.co/apple/OpenELM-3B-Instruct) | 3.04 | Edge instruction following | apple-amlr | `8288250` |
| [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | 3.08 | Edge instruction following | apache-2.0 | `fcdab60` |
| [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | 3.21 | Edge instruction following | llama3.2 · gated | `0cb88a4` |
| [CohereLabs/tiny-aya-global](https://huggingface.co/CohereLabs/tiny-aya-global) | 3.35 | Multilingual corrections | cc-by-nc-4.0 · gated | `4694bd7` |
| [deepseek-ai/DeepSeek-OCR-2](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) | 3.39 | Document extraction¹ | apache-2.0 | `aaa02f3` |
| [ibm-granite/granite-4.2-3b](https://huggingface.co/ibm-granite/granite-4.2-3b) | 3.66 | Edge instruction following | apache-2.0 | `4e9c275` |
| [microsoft/Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | 3.84 | Edge instruction following | mit | `cfbefac` |
| [microsoft/Phi-4-mini-reasoning](https://huggingface.co/microsoft/Phi-4-mini-reasoning) | 3.84 | Reasoning budgets | mit | `0e3b1e2` |
| [mistralai/Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | 3.85 | Text and charts | apache-2.0 | `d07744a` |
| [Nanbeige/Nanbeige4.1-3B](https://huggingface.co/Nanbeige/Nanbeige4.1-3B) | 3.93 | Edge instruction following | apache-2.0 | `9c4555c` |
| [ibm-granite/granite-vision-5.0-4b](https://huggingface.co/ibm-granite/granite-vision-5.0-4b) | 4.00 | Chart grounding | apache-2.0 | `3f33665` |

## Compact candidates

38 checkpoints from 4B to below 10B.

| Checkpoint | Total B ≈ | First probe | License tag | Revision |
| --- | ---: | --- | --- | --- |
| [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 4.02 | General reasoning | apache-2.0 | `cdbee75` |
| [Qwen/Qwen3-4B-Thinking-2507](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507) | 4.02 | Reasoning budgets | apache-2.0 | `768f209` |
| [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it) | 4.30 | Text and charts | gemma · gated | `093f9f3` |
| [google/translategemma-4b-it](https://huggingface.co/google/translategemma-4b-it) | 4.30 | Multilingual corrections | gemma · gated | `10042cb` |
| [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | 4.44 | Chart grounding | apache-2.0 | `ebb281e` |
| [microsoft/Fara1.5-4B](https://huggingface.co/microsoft/Fara1.5-4B) | 4.54 | Action selection¹ | mit | `776a33a` |
| **[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)** | 4.66 | Text and charts | apache-2.0 | `851bf6e` |
| [allenai/Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B) | 4.88 | Chart grounding | apache-2.0 | `5df8da1` |
| **[google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it)** | 5.12 | Text and charts | apache-2.0 | `4adf157` |
| [nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16) | 5.12 | General reasoning | Custom | `a72c56a` |
| [google/gemma-3n-E2B-it](https://huggingface.co/google/gemma-3n-E2B-it) | 5.44 | Text and charts | gemma · gated | `5e092eb` |
| [microsoft/Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct) | 5.57 | Chart grounding | mit | `93f923e` |
| [arcee-ai/Trinity-Nano-Preview](https://huggingface.co/arcee-ai/Trinity-Nano-Preview) | 6.12 | Sparse inference | Custom | `e2ef4a3` |
| [ibm-granite/granite-4.0-h-tiny](https://huggingface.co/ibm-granite/granite-4.0-h-tiny) | 6.94 | Structured extraction | apache-2.0 | `791e0d3` |
| [allenai/Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct) | 7.30 | General reasoning | apache-2.0 | `6e5971d` |
| [allenai/Olmo-3-7B-Think](https://huggingface.co/allenai/Olmo-3-7B-Think) | 7.30 | Reasoning budgets | apache-2.0 | `d97e442` |
| [Qwen/Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) | 7.62 | Code and repair | apache-2.0 | `c03e6d3` |
| [deepseek-ai/DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) | 7.62 | Reasoning budgets | mit | `916b56a` |
| [XiaomiMiMo/MiMo-7B-RL](https://huggingface.co/XiaomiMiMo/MiMo-7B-RL) | 7.83 | General reasoning | mit | `732bc55` |
| [google/gemma-3n-E4B-it](https://huggingface.co/google/gemma-3n-E4B-it) | 7.85 | Text and charts | gemma · gated | `c1221e9` |
| [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | 8.00 | Text and charts | apache-2.0 | `4ecc2ba` |
| [CohereLabs/aya-expanse-8b](https://huggingface.co/CohereLabs/aya-expanse-8b) | 8.03 | Multilingual corrections | cc-by-nc-4.0 · gated | `5062468` |
| [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | 8.03 | General reasoning | llama3.1 · gated | `0e9e39f` |
| [deepseek-ai/DeepSeek-R1-Distill-Llama-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B) | 8.03 | Reasoning budgets | mit | `6a6f4aa` |
| [openbmb/MiniCPM4.1-8B](https://huggingface.co/openbmb/MiniCPM4.1-8B) | 8.19 | General reasoning | apache-2.0 | `3a8dfed` |
| [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 8.19 | General reasoning | apache-2.0 | `b968826` |
| [deepseek-ai/DeepSeek-R1-0528-Qwen3-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B) | 8.19 | Reasoning budgets | mit | `6e8885a` |
| [XiaomiMiMo/MiMo-VL-7B-RL](https://huggingface.co/XiaomiMiMo/MiMo-VL-7B-RL) | 8.31 | Chart grounding | mit | `a0dffcf` |
| [CohereLabs/aya-vision-8b](https://huggingface.co/CohereLabs/aya-vision-8b) | 8.63 | Multilingual corrections | cc-by-nc-4.0 · gated | `d7601ac` |
| [allenai/Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B) | 8.70 | Chart grounding | apache-2.0 | `41612eb` |
| [openbmb/MiniCPM-V-4_5](https://huggingface.co/openbmb/MiniCPM-V-4_5) | 8.70 | Chart grounding | apache-2.0 | `14a2004` |
| [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 8.77 | Chart grounding | apache-2.0 | `0c351dd` |
| **[ibm-granite/granite-4.2-8b](https://huggingface.co/ibm-granite/granite-4.2-8b)** | 8.79 | Structured extraction | apache-2.0 | `a704214` |
| [nvidia/NVIDIA-Nemotron-Nano-9B-v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2) | 8.89 | General reasoning | Custom | `6533e8d` |
| [mistralai/Ministral-3-8B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) | 8.92 | Text and charts | apache-2.0 | `d2ff65a` |
| [openbmb/MiniCPM-o-4_5](https://huggingface.co/openbmb/MiniCPM-o-4_5) | 9.37 | Chart grounding | apache-2.0 | `fb09628` |
| [microsoft/Fara1.5-9B](https://huggingface.co/microsoft/Fara1.5-9B) | 9.41 | Action selection¹ | mit | `1a93677` |
| **[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)** | 9.65 | Text and charts | apache-2.0 | `c202236` |

## Mid-size candidates

15 checkpoints from 10B to below 20B.

| Checkpoint | Total B ≈ | First probe | License tag | Revision |
| --- | ---: | --- | --- | --- |
| [zai-org/GLM-4.6V-Flash](https://huggingface.co/zai-org/GLM-4.6V-Flash) | 10.29 | Chart grounding | mit | `411bb4d` |
| [zai-org/GLM-4.1V-9B-Thinking](https://huggingface.co/zai-org/GLM-4.1V-9B-Thinking) | 10.29 | Reasoning budgets | mit | `3c1471e` |
| [meta-llama/Llama-3.2-11B-Vision-Instruct](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct) | 10.67 | Chart grounding | llama3.2 · gated | `9eb2daa` |
| **[google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it)** | 11.96 | Text and charts | apache-2.0 | `43c9d01` |
| [google/gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it) | 12.19 | Text and charts | gemma · gated | `96b6f1e` |
| [google/translategemma-12b-it](https://huggingface.co/google/translategemma-12b-it) | 12.19 | Multilingual corrections | gemma · gated | `d1b225e` |
| **[mistralai/Ministral-3-14B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512)** | 13.95 | Text and charts | apache-2.0 | `d5c22c8` |
| [mistralai/Ministral-3-14B-Reasoning-2512](https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512) | 13.95 | Reasoning budgets | apache-2.0 | `5d85865` |
| [microsoft/phi-4](https://huggingface.co/microsoft/phi-4) | 14.66 | General reasoning | mit | `2db69c1` |
| [microsoft/Phi-4-reasoning-plus](https://huggingface.co/microsoft/Phi-4-reasoning-plus) | 14.66 | Reasoning budgets | mit | `69baf85` |
| [microsoft/Phi-4-reasoning](https://huggingface.co/microsoft/Phi-4-reasoning) | 14.66 | Reasoning budgets | mit | `1de18ec` |
| [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) | 14.77 | General reasoning | apache-2.0 | `40c0698` |
| [deepseek-ai/DeepSeek-R1-Distill-Qwen-14B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B) | 14.77 | Reasoning budgets | mit | `1df8507` |
| [moonshotai/Moonlight-16B-A3B-Instruct](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct) | 15.96 | General reasoning | mit | `4e735b0` |
| [inclusionAI/Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0) | 16.26 | Sparse inference | mit | `a810f64` |

## Larger local candidates

43 checkpoints from 20B to below 50B.

| Checkpoint | Total B ≈ | First probe | License tag | Revision |
| --- | ---: | --- | --- | --- |
| **[openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)** | 20.92 | Sparse inference | apache-2.0 | `6cee5e8` |
| [openai/gpt-oss-safeguard-20b](https://huggingface.co/openai/gpt-oss-safeguard-20b) | 20.91 | Policy classification¹ | apache-2.0 | `8a11e17` |
| [baidu/ERNIE-4.5-21B-A3B-Thinking](https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-Thinking) | 21.82 | Reasoning budgets | apache-2.0 | `4341bb4` |
| [LiquidAI/LFM2-24B-A2B](https://huggingface.co/LiquidAI/LFM2-24B-A2B) | 23.84 | General reasoning | Custom | `20052c4` |
| [mistralai/Mistral-Small-3.2-24B-Instruct-2506](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506) | 24.01 | General reasoning | apache-2.0 | `95a6d26` |
| [mistralai/Magistral-Small-2509](https://huggingface.co/mistralai/Magistral-Small-2509) | 24.01 | Reasoning budgets | apache-2.0 | `a31cc96` |
| [mistralai/Devstral-Small-2-24B-Instruct-2512](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512) | 24.01 | Code and repair | apache-2.0 | `d9ff3a2` |
| **[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)** | 25.81 | Text and charts | apache-2.0 | `4d7ae49` |
| [google/diffusiongemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it) | 25.82 | Decoding efficiency¹ | apache-2.0 | `cd40195` |
| **[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** | 26.39 | Recurrent reasoning | apache-2.0 | `5703cc2` |
| **[sabicap/sabi-noema-1.5](https://huggingface.co/sabicap/sabi-noema-1.5)** | 27.36 | Agent recovery | apache-2.0 | `5124b31` |
| [microsoft/Fara1.5-27B](https://huggingface.co/microsoft/Fara1.5-27B) | 27.36 | Action selection¹ | mit | `299c840` |
| [google/gemma-3-27b-it](https://huggingface.co/google/gemma-3-27b-it) | 27.43 | Text and charts | gemma · gated | `005ad34` |
| [google/translategemma-27b-it](https://huggingface.co/google/translategemma-27b-it) | 27.43 | Multilingual corrections | gemma · gated | `7d10f0b` |
| **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** | 27.78 | Text and charts | apache-2.0 | `3756181` |
| [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | 27.78 | Text and charts | apache-2.0 | `1cda14d` |
| [Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) | 27.78 | Text and charts | apache-2.0 | `81a287c` |
| [ibm-granite/granite-4.2-30b](https://huggingface.co/ibm-granite/granite-4.2-30b) | 29.28 | Structured extraction | apache-2.0 | `9e668ce` |
| [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) | 29.78 | Text and charts | apache-2.0 | `1b461a2` |
| **[meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** | 29.78 | Text and charts | apache-2.0 | `4bc2b40` |
| [CohereLabs/North-Mini-Code-1.0](https://huggingface.co/CohereLabs/North-Mini-Code-1.0) | 30.48 | Code and repair | apache-2.0 | `d11e61a` |
| [Qwen/Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) | 30.53 | Sparse inference | apache-2.0 | `0d7cf23` |
| [Qwen/Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct) | 30.53 | Code and repair | apache-2.0 | `b2cff64` |
| [Qwen/Qwen3-30B-A3B-Thinking-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507) | 30.53 | Reasoning budgets | apache-2.0 | `144afc2` |
| [Qwen/Qwen3-VL-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct) | 31.07 | Chart grounding | apache-2.0 | `9c4b90e` |
| [zai-org/GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) | 31.22 | General reasoning | mit | `7dd2089` |
| **[google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it)** | 31.27 | Text and charts | apache-2.0 | `842da37` |
| [nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16) | 31.58 | General reasoning | Custom | `bf77c31` |
| [nvidia/Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) | 31.58 | Reasoning budgets | Custom | `382ac0c` |
| [LGAI-EXAONE/EXAONE-4.0-32B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B) | 32.00 | General reasoning | Custom | `a1d54d1` |
| [allenai/Olmo-3.1-32B-Think](https://huggingface.co/allenai/Olmo-3.1-32B-Think) | 32.23 | Reasoning budgets | apache-2.0 | `97ade57` |
| [allenai/Olmo-3.1-32B-Instruct](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct) | 32.23 | General reasoning | apache-2.0 | `ac0587e` |
| [zai-org/GLM-4-32B-0414](https://huggingface.co/zai-org/GLM-4-32B-0414) | 32.57 | General reasoning | mit | `077b5c2` |
| [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) | 32.76 | General reasoning | apache-2.0 | `9216db5` |
| [Qwen/Qwen2.5-Coder-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct) | 32.76 | Code and repair | apache-2.0 | `381fc96` |
| [Qwen/QwQ-32B](https://huggingface.co/Qwen/QwQ-32B) | 32.76 | Reasoning budgets | apache-2.0 | `976055f` |
| [deepseek-ai/DeepSeek-R1-Distill-Qwen-32B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B) | 32.76 | Reasoning budgets | mit | `711ad2e` |
| **[nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16)** | 33.02 | Reasoning budgets | Custom | `e5e9932` |
| [CohereLabs/aya-vision-32b](https://huggingface.co/CohereLabs/aya-vision-32b) | 33.14 | Multilingual corrections | cc-by-nc-4.0 · gated | `0554d66` |
| [Qwen/Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) | 33.36 | Chart grounding | apache-2.0 | `0cfaf48` |
| **[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)** | 35.95 | Text and charts | apache-2.0 | `345d467` |
| [Qwen/Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | 35.95 | Text and charts | apache-2.0 | `2508b24` |
| [ByteDance-Seed/Seed-OSS-36B-Instruct](https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct) | 36.15 | General reasoning | apache-2.0 | `811c816` |
