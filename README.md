# TensorBench — Frontier LLM Evaluation Suite & Interactive Studio

A pluggable evaluation harness and X/Twitter-ready Interactive Showcase Studio for benchmarking frontier LLMs (each with its own API, endpoint, aliases, and auth) across **11 capability suites (68 tasks)** — runnable via `uv run tensorbench` (or `uv run harness`):

1. **`creative_image` (5)** — BrushArena-style `p5.js` Tokyo rain painting, parametric coral growth, classic Pelican-on-Bicycle SVG, Octopus Pianist SVG, and ShaderBench WebGL2 GLSL ray-marching.
2. **`creative_music` (4)** — TuneLM-style Strudel live-coding composition, strict negative-constraint ("NO drums") contract enforcement, Strudel edit/repair, and a playable Web Audio poly-synth + 16-step sequencer.
3. **`webdev` (4)** — DesignArena editorial watchmaker/bullion storefront, single-file Retro Desktop OS (`NoemaOS 95`), FlowForge Kanban + CI/CD pipeline app, and Orbital Telemetry Dashboard.
4. **`gamedev` (5)** — 12 balls in a rotating heptagon (zero-engine physics), Three.js 3D Rubik's Cube with auto-unscrambler, 3D Procedural City Flight Simulator, Neon Vector Asteroids, and 3D Solar System with orbital editing & collisions.
5. **`logic` (9)** — SimpleBench physical traps, 5-door Monty Hall (knowledgeable vs. ignorant host), state-machine Constrained River Crossing, Knights/Knaves + Periodic Table cipher, and ARC-style grid induction, plus route planning and transaction replay. Challenges cover robust pickup routes and conflicting witnesses.
6. **`math` (9)** — AIME combinatorics, asymmetric absorbing Markov chain, exact 3D optimization, FTC proof-flaw critique, and Frontier Math (prime-factor LCM triples + weighted binomial modular sum), plus stratified rates and constrained scheduling. Challenges cover conditional hitting times and graph symmetries.
7. **`coding` (7)** — $O(N \log N)$ weighted interval scheduling, async TTL cache concurrency bug hunt, formal EBNF recursive-descent parser (no `eval`), and surgical legacy billing proration refactor, plus SQL joins. Challenges cover window functions and concurrent retry schedules.
8. **`agentic_tools` (6)** — BFCL v4 parallel tool calls, τ²-bench multi-turn policy loop, Sabi-Noema write-test-repair SemVer coding loop, and Terminal-Bench style 3-file Python repo debugging sandbox, plus paginated tool recovery. Challenges cover reservation recovery after stale quotes and timeouts.
9. **`long_context_factuality` (5)** — AA-LCR ~30k-char cross-document incident RCA and Sabi-Noema autonomous abstention / factuality calibration, plus policy revisions and shipment reconciliation. Challenges cover historical ledger corrections.
10. **`writing_robustness` (5)** — IFBench strict token/word-count lipogram gauntlet, `r/LocalLLaMA` "Wheel Planet" speculative prose, and ambiguity/premise-trap checksums, plus multilingual updates. Challenges cover multilingual shipment revisions across time zones.
11. **`vision` (4)** — UI screenshot-to-HTML recreation, dense financial chart OCR + multi-step math, and visual microservice architecture bug hunt. Challenges cover constrained allocation from chart data.

---

## Quick Start

```bash
# 1. Install dependencies (including Playwright for headless screenshots & VLM visual judging)
uv sync --extra browser
uv run playwright install chromium

# 2. List registered models (reads .env and .env.local automatically) & all 63 tasks
uv run harness list

# 3. Verify API connectivity (target models + Gemini 4 Neon VLM Judge)
uv run harness check-models --models SabiNoema1.5,Gemini4NeonJudge

# 4. Run benchmark with Playwright screenshot capture + Gemini 4 Neon VLM Judge (subjective tasks only by default!)
uv run harness run \
  --models SabiNoema1.5 \
  --suites creative_image,creative_music,webdev,gamedev,vision \
  --browser \
  --judge Gemini4NeonJudge \
  --concurrency 3

# Run deterministic suites with 3-trial pass@k consistency (zero judge cost!)
uv run harness run \
  --models SabiNoema1.5 \
  --suites logic,math,coding,agentic_tools,long_context_factuality,vision \
  --trials 3 \
  --concurrency 3

# Dual-judge panel for public X/Twitter reviews
uv run harness run --models SabiNoema1.5 --browser --judge GeminiFlashJudge,GeminiProJudge

# 5. Launch the Interactive Studio (Showcase, Pareto Frontier, Strudel Player, Blind Arena & Elo)
uv run harness serve --port 8000

# 6. Export a 100% static shareable Studio bundle (drop onto GitHub Pages / Vercel / Cloudflare Pages!)
uv run harness export-static --run latest_merged --out dist_showcase
```

---

## Adding a New Model or Judge

Copy `models/_template/` into `models/<ModelName>/`:
- Supports `openai_compat`, `anthropic`, `gemini`, or `custom` (`adapter.py`).
- Secrets are automatically loaded from `models/<ModelName>/.env`, `.env.local`, or root `.env` / `.env.local` (all gitignored).
