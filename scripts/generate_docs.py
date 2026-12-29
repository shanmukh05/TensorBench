"""Generate a self-contained, visual HTML documentation catalog of the entire TensorBench TestSuite.

Reads directly from `suites/*/*/task.yaml` and `models/*/config.yaml` so documentation
always stays in sync with the actual TestSuite.

Output: `docs/testsuite_catalog.html`
"""

from __future__ import annotations

import base64
import html
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from harness.models_schema import TaskDefinition
from harness.registry import ROOT_DIR, SUITE_METADATA, discover_models, discover_tasks

SUITE_ACCENTS: dict[str, tuple[str, str]] = {
    "creative_image": ("#f472b6", "BrushArena · Simon Willison SVG · ShaderBench"),
    "creative_music": ("#c084fc", "shanmukh05/TuneLM (Strudel) · Web Audio DSP"),
    "webdev": ("#38bdf8", "WebDev Arena · DesignArena · Sabi-Noema FlowForge"),
    "gamedev": ("#fb923c", "AI Test Museum · 3JSBench / AA-3D · X Viral Demos"),
    "logic": ("#34d399", "SimpleBench · r/LocalLLaMA Traps · ARC-AGI"),
    "math": ("#fbbf24", "AIME · LiveBench · FrontierMath · Statistics"),
    "coding": ("#60a5fa", "LiveCodeBench v6 · KCORES · DeepSWE"),
    "agentic_tools": ("#22d3ee", "BFCL v4 · τ²-bench · Terminal-Bench 2.1 (Sabi-Noema)"),
    "long_context_factuality": ("#a78bfa", "AA-LCR · Sabi-Noema Autonomous Abstention"),
    "writing_robustness": ("#f87171", "IFBench · r/LocalLLaMA Prose & Checksums"),
    "vision": ("#2dd4bf", "Design2Code · ChartQA · Architecture Diagram QA"),
}


def _mini_svg_for_task(t: TaskDefinition, accent: str) -> str:
    """Return a clean bespoke inline SVG schematic representing the task's visual domain & I/O."""
    if t.input_images and t.task_dir:
        img_path = t.task_dir / t.input_images[0]
        if img_path.exists():
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            return f'<img src="data:image/png;base64,{b64}" alt="Input visual for {html.escape(t.id)}" class="task-img" />'

    s = t.suite
    if s == "creative_image":
        if t.artifact_type == "glsl":
            return f'''<svg viewBox="0 0 280 110" class="mini-svg">
              <defs><radialGradient id="g_{t.id}" cx="50%" cy="42%" r="55%"><stop offset="0%" stop-color="#22d3ee"/><stop offset="55%" stop-color="#6366f1" stop-opacity="0.5"/><stop offset="100%" stop-color="#090d16"/></radialGradient></defs>
              <rect width="280" height="110" fill="url(#g_{t.id})"/>
              <polygon points="140,14 168,48 140,74 112,48" fill="rgba(34,211,238,0.28)" stroke="#67e8f9" stroke-width="1.8"/>
              <line x1="140" y1="14" x2="140" y2="74" stroke="#a5f3fc" stroke-width="1"/>
              <path d="M0 84 Q35 74 70 84 T140 84 T210 84 T280 84" fill="none" stroke="#38bdf8" stroke-width="1.8" opacity="0.8"/>
              <path d="M0 95 Q35 87 70 95 T140 95 T210 95 T280 95" fill="none" stroke="#818cf8" stroke-width="1.4" opacity="0.6"/>
              <text x="12" y="20" fill="#cbd5e1" font-size="9" font-family="monospace">GLSL ES 3.00 · SDF Raymarch</text>
            </svg>'''
        if t.artifact_type == "svg":
            return f'''<svg viewBox="0 0 280 110" class="mini-svg">
              <rect width="280" height="110" fill="#0d1320"/>
              <g stroke="#1e293b" stroke-width="1"><line x1="0" y1="55" x2="280" y2="55"/><line x1="140" y1="0" x2="140" y2="110"/></g>
              <path d="M55 80 C85 20, 165 20, 215 75" fill="none" stroke="{accent}" stroke-width="2.4"/>
              <line x1="55" y1="80" x2="85" y2="20" stroke="#64748b" stroke-dasharray="3 3"/>
              <line x1="215" y1="75" x2="165" y2="20" stroke="#64748b" stroke-dasharray="3 3"/>
              <circle cx="55" cy="80" r="4" fill="#fff"/><circle cx="215" cy="75" r="4" fill="#fff"/>
              <circle cx="85" cy="20" r="3.5" fill="{accent}"/><circle cx="165" cy="20" r="3.5" fill="{accent}"/>
              <text x="12" y="20" fill="#cbd5e1" font-size="9" font-family="monospace">&lt;svg viewBox&gt; · Bezier Spatial</text>
            </svg>'''
        return '''<svg viewBox="0 0 280 110" class="mini-svg">
          <rect width="280" height="110" fill="#0c101b"/>
          <rect x="26" y="24" width="38" height="62" rx="3" fill="#1e293b" stroke="#f472b6" stroke-opacity="0.5"/>
          <rect x="216" y="20" width="38" height="66" rx="3" fill="#1e293b" stroke="#22d3ee" stroke-opacity="0.5"/>
          <circle cx="72" cy="40" r="9" fill="#fb923c" opacity="0.85"/><circle cx="206" cy="36" r="8" fill="#f43f5e" opacity="0.85"/>
          <line x1="64" y1="86" x2="128" y2="56" stroke="#334155"/><line x1="216" y1="86" x2="152" y2="56" stroke="#334155"/>
          <ellipse cx="140" cy="92" rx="46" ry="7" fill="none" stroke="#22d3ee" opacity="0.45"/>
          <text x="12" y="18" fill="#cbd5e1" font-size="9" font-family="monospace">p5.js Canvas · Generative Art</text>
        </svg>'''

    if s == "creative_music":
        bars = "".join(
            f'<rect x="{22 + i * 14}" y="{88 - h}" width="8" height="{h}" rx="2" fill="{accent}" opacity="{0.45 + (i % 3)*0.2}"/>'
            for i, h in enumerate([24, 48, 34, 62, 42, 54, 28, 66, 46, 32, 58, 40, 50, 30, 44, 26])
        )
        lbl = "Web Audio DSP + 16-Step Seq" if t.artifact_type == "html" else "Strudel JS · TidalCycles Pattern"
        return f'''<svg viewBox="0 0 280 110" class="mini-svg">
          <rect width="280" height="110" fill="#0e0c1a"/>
          {bars}
          <line x1="16" y1="90" x2="264" y2="90" stroke="#334155"/>
          <text x="12" y="18" fill="#e9d5ff" font-size="9" font-family="monospace">♪ {lbl}</text>
        </svg>'''

    if s == "webdev":
        return f'''<svg viewBox="0 0 280 110" class="mini-svg">
          <rect width="280" height="110" fill="#0b111d"/>
          <rect x="16" y="16" width="175" height="80" rx="6" fill="#131c2e" stroke="#2c3e5e"/>
          <rect x="16" y="16" width="175" height="14" rx="6" fill="#1c2942"/>
          <circle cx="25" cy="23" r="2.2" fill="#f87171"/><circle cx="33" cy="23" r="2.2" fill="#fbbf24"/><circle cx="41" cy="23" r="2.2" fill="#34d399"/>
          <rect x="26" y="38" width="66" height="22" rx="4" fill="{accent}" opacity="0.25" stroke="{accent}"/>
          <rect x="98" y="38" width="84" height="22" rx="4" fill="#1e293b"/>
          <rect x="26" y="66" width="156" height="20" rx="4" fill="#1e293b"/>
          <rect x="206" y="24" width="56" height="72" rx="7" fill="#131c2e" stroke="{accent}" stroke-opacity="0.7"/>
          <rect x="213" y="36" width="42" height="16" rx="3" fill="{accent}" opacity="0.3"/>
          <rect x="213" y="57" width="42" height="28" rx="3" fill="#1e293b"/>
          <text x="206" y="18" fill="#94a3b8" font-size="8" font-family="monospace">Desktop+Mobile</text>
        </svg>'''

    if s == "gamedev":
        return f'''<svg viewBox="0 0 280 110" class="mini-svg">
          <rect width="280" height="110" fill="#110e18"/>
          <polygon points="140,14 182,30 192,72 162,98 118,98 88,72 98,30" fill="none" stroke="{accent}" stroke-width="2"/>
          <circle cx="126" cy="58" r="8" fill="#38bdf8"/><circle cx="152" cy="70" r="8" fill="#f472b6"/><circle cx="144" cy="42" r="8" fill="#34d399"/>
          <path d="M126 58 L112 48" stroke="#38bdf8" stroke-dasharray="2 2"/><path d="M152 70 L168 58" stroke="#f472b6" stroke-dasharray="2 2"/>
          <text x="12" y="18" fill="#fed7aa" font-size="9" font-family="monospace">60fps Loop · Physics / 3D</text>
        </svg>'''

    if s == "logic":
        return f'''<svg viewBox="0 0 280 110" class="mini-svg">
          <rect width="280" height="110" fill="#0b1514"/>
          <rect x="20" y="38" width="58" height="34" rx="6" fill="#132624" stroke="{accent}"/>
          <rect x="111" y="38" width="58" height="34" rx="6" fill="#132624" stroke="{accent}"/>
          <rect x="202" y="38" width="58" height="34" rx="6" fill="#132624" stroke="#38bdf8"/>
          <line x1="78" y1="55" x2="111" y2="55" stroke="{accent}" stroke-width="1.8"/>
          <line x1="169" y1="55" x2="202" y2="55" stroke="{accent}" stroke-width="1.8"/>
          <text x="49" y="58" fill="#d1fae5" font-size="9" text-anchor="middle" font-family="monospace">State 0</text>
          <text x="140" y="58" fill="#d1fae5" font-size="9" text-anchor="middle" font-family="monospace">Rules</text>
          <text x="231" y="58" fill="#bae6fd" font-size="9" text-anchor="middle" font-family="monospace">Verify</text>
          <text x="12" y="18" fill="#a7f3d0" font-size="9" font-family="monospace">Deterministic Logic Check</text>
        </svg>'''

    if s == "math":
        return f'''<svg viewBox="0 0 280 110" class="mini-svg">
          <rect width="280" height="110" fill="#15120b"/>
          <text x="140" y="64" fill="{accent}" font-size="24" font-family="Georgia,serif" text-anchor="middle">∑ f(x) ≡ N (mod m)</text>
          <text x="12" y="18" fill="#fde68a" font-size="9" font-family="monospace">Exact Rational / SymPy Verified</text>
        </svg>'''

    if s == "coding":
        return '''<svg viewBox="0 0 280 110" class="mini-svg">
          <rect width="280" height="110" fill="#0b111c"/>
          <text x="16" y="34" fill="#60a5fa" font-size="10" font-family="monospace">def solve(spec):</text>
          <text x="28" y="50" fill="#cbd5e1" font-size="10" font-family="monospace">  # O(N log N) / Async</text>
          <text x="28" y="66" fill="#34d399" font-size="10" font-family="monospace">  assert pytest_all_pass()</text>
          <rect x="180" y="76" width="84" height="20" rx="5" fill="rgba(52,211,153,0.18)" stroke="#34d399"/>
          <text x="222" y="89" fill="#34d399" font-size="9" font-family="monospace" text-anchor="middle">PYTEST PASS</text>
        </svg>'''

    if s == "agentic_tools":
        return f'''<svg viewBox="0 0 280 110" class="mini-svg">
          <rect width="280" height="110" fill="#09141a"/>
          <rect x="16" y="34" width="66" height="42" rx="6" fill="#132530" stroke="{accent}"/>
          <text x="49" y="58" fill="#cffafe" font-size="9.5" text-anchor="middle" font-family="monospace">LLM Agent</text>
          <rect x="112" y="22" width="68" height="26" rx="5" fill="#172b3a" stroke="#60a5fa"/>
          <text x="146" y="38" fill="#bae6fd" font-size="8.5" text-anchor="middle" font-family="monospace">tool_call()</text>
          <rect x="112" y="62" width="68" height="26" rx="5" fill="#132b24" stroke="#34d399"/>
          <text x="146" y="78" fill="#a7f3d0" font-size="8.5" text-anchor="middle" font-family="monospace">sandbox_res</text>
          <rect x="206" y="34" width="58" height="42" rx="6" fill="#1a1f36" stroke="#a78bfa"/>
          <text x="235" y="58" fill="#ddd6fe" font-size="9" text-anchor="middle" font-family="monospace">Verify</text>
          <path d="M82 46 L112 35" stroke="{accent}" stroke-width="1.5"/>
          <path d="M112 75 L82 64" stroke="#34d399" stroke-width="1.5"/>
          <path d="M180 55 L206 55" stroke="#a78bfa" stroke-width="1.5"/>
          <text x="12" y="15" fill="#67e8f9" font-size="8.5" font-family="monospace">Multi-Turn Sandbox Loop</text>
        </svg>'''

    if s == "long_context_factuality":
        return f'''<svg viewBox="0 0 280 110" class="mini-svg">
          <rect width="280" height="110" fill="#110e1c"/>
          <rect x="16" y="28" width="52" height="62" rx="4" fill="#1e1b33" stroke="#4c4478"/>
          <rect x="78" y="28" width="52" height="62" rx="4" fill="#1e1b33" stroke="#4c4478"/>
          <rect x="140" y="28" width="52" height="62" rx="4" fill="#1e1b33" stroke="#4c4478"/>
          <circle cx="42" cy="48" r="5" fill="{accent}"/><circle cx="104" cy="64" r="5" fill="#22d3ee"/><circle cx="166" cy="44" r="5" fill="#34d399"/>
          <path d="M47 48 L99 64 L161 44 L224 58" fill="none" stroke="{accent}" stroke-width="1.6" stroke-dasharray="3 2"/>
          <rect x="210" y="42" width="54" height="32" rx="6" fill="#241c3d" stroke="{accent}"/>
          <text x="237" y="61" fill="#ede9fe" font-size="9" text-anchor="middle" font-family="monospace">RCA / Cal</text>
          <text x="12" y="18" fill="#ddd6fe" font-size="9" font-family="monospace">30K-Char Synthesis &amp; Abstain</text>
        </svg>'''

    return f'''<svg viewBox="0 0 280 110" class="mini-svg">
      <rect width="280" height="110" fill="#180e12"/>
      <line x1="20" y1="36" x2="170" y2="36" stroke="#cbd5e1" stroke-width="2" opacity="0.6"/>
      <line x1="20" y1="52" x2="210" y2="52" stroke="#cbd5e1" stroke-width="2" opacity="0.6"/>
      <line x1="20" y1="68" x2="245" y2="68" stroke="{accent}" stroke-width="2"/>
      <text x="12" y="18" fill="#fecaca" font-size="9" font-family="monospace">Strict Constraints · Prose Craft</text>
    </svg>'''


def _describe_input(t: TaskDefinition) -> str:
    parts = []
    if t.input_images:
        parts.append(f"Multimodal PNG ({', '.join(t.input_images)}) + Text Prompt")
    elif t.prompt_generator:
        parts.append("Seeded prompt generated at runtime")
    else:
        parts.append("Text Prompt + System Spec")
    if t.tools_schema:
        tool_names = [x.get("function", {}).get("name", "?") for x in t.tools_schema]
        mode = f"Multi-turn ({t.max_turns} max turns)" if t.multi_turn else "Single-turn Parallel"
        parts.append(f"{mode} Tools: `{', '.join(tool_names)}`")
    return " · ".join(parts)


def _describe_output(t: TaskDefinition) -> str:
    mapping = {
        "p5js": "Self-contained `p5.js` HTML canvas (`artifact.html`)",
        "svg": "Standalone `<svg>` vector + auto-wrapped `preview.html`",
        "glsl": "WebGL2 GLSL fragment shader HTML (`artifact.html`)",
        "strudel": "Executable Strudel JS (`artifact.strudel.js`) + playable `strudel.cc` URL",
        "html": "Self-contained interactive HTML/CSS/JS app (`artifact.html`)",
        "python": "Executable Python 3 module (`artifact.py`)",
        "json": "Strict schema JSON object (`artifact.json`)",
        "tool_calls": "Structured OpenAI/Gemini/Anthropic function calls",
        "text": "Structured prose / multi-turn engineering summary (`artifact.txt`)",
    }
    return mapping.get(t.artifact_type, t.artifact_type)


def _describe_verification(t: TaskDefinition) -> str:
    has_py = bool(t.task_dir and (t.task_dir / "verify.py").exists())
    modes = []
    if t.expected.get("answers") or (t.prompt_generator and not t.multi_turn):
        modes.append("Structured answer comparison")
    elif has_py:
        modes.append("Custom Python Deterministic Verifier (`verify.py`)")
    elif t.artifact_type == "strudel":
        modes.append("Node.js `vm.Script` JS Syntax + Mini-Notation Balance + TuneLM Contract Check")
    elif t.artifact_type in ("html", "p5js", "glsl", "svg"):
        modes.append("Structural HTML/SVG Validator")
    if "render" in t.eval_modes:
        extra = " + Frame 2 (+1.4s)" if t.suite in ("gamedev", "creative_image") and t.artifact_type != "svg" else (
            " + Mobile (390px)" if t.suite == "webdev" else ""
        )
        modes.append(f"Playwright Headless Render (Desktop{extra} + 0 JS Error Check)")
    if "judge" in t.eval_modes:
        modes.append("Multimodal VLM Judge (`Gemini4NeonJudge` visual + rubric 0–10)")
    return " + ".join(modes) or "Manual Studio Inspection"


def render_html_catalog() -> str:

    tasks = discover_tasks()
    models = discover_models()
    by_suite: dict[str, list[TaskDefinition]] = {}
    for t in tasks:
        by_suite.setdefault(t.suite, []).append(t)

    diff_counts = Counter(t.difficulty for t in tasks)
    auto_count = sum(1 for t in tasks if "auto" in t.eval_modes)
    render_count = sum(1 for t in tasks if "render" in t.eval_modes)
    judge_count = sum(1 for t in tasks if "judge" in t.eval_modes)
    multi_turn_count = sum(1 for t in tasks if t.multi_turn)
    vision_count = sum(1 for t in tasks if t.input_images)

    # Suite Coverage Stacked Bar SVG
    suite_order = list(SUITE_METADATA.keys())
    bar_rows = []
    for idx, sid in enumerate(suite_order):
        stasks = by_suite.get(sid, [])
        if not stasks:
            continue
        meta = SUITE_METADATA[sid]
        accent, _ = SUITE_ACCENTS.get(sid, ("#6366f1", ""))
        y = 14 + idx * 32
        std_n = sum(1 for x in stasks if x.difficulty == "standard")
        hard_n = sum(1 for x in stasks if x.difficulty == "hard")
        fr_n = sum(1 for x in stasks if x.difficulty == "frontier")
        scale = 360 / max(map(len, by_suite.values()))
        x0 = 220
        bar_rows.append(
            f'<text x="210" y="{y + 15}" fill="#cbd5e1" font-size="12" font-weight="600" text-anchor="end">{html.escape(meta["title"])}</text>'
            f'<rect x="{x0}" y="{y + 2}" width="{std_n * scale}" height="18" rx="3" fill="#34d399"/>'
            f'<rect x="{x0 + std_n * scale}" y="{y + 2}" width="{hard_n * scale}" height="18" rx="3" fill="#6366f1"/>'
            f'<rect x="{x0 + (std_n + hard_n) * scale}" y="{y + 2}" width="{fr_n * scale}" height="18" rx="3" fill="#f472b6"/>'
            f'<text x="{x0 + len(stasks) * scale + 10}" y="{y + 15}" fill="#94a3b8" font-size="11.5" font-family="monospace">{len(stasks)} tasks ({std_n}S / {hard_n}H / {fr_n}F)</text>'
        )
    coverage_svg_h = 36 + len(suite_order) * 32
    coverage_svg = f'''<svg viewBox="0 0 760 {coverage_svg_h}" style="width:100%; height:auto;">
      {"".join(bar_rows)}
      <g transform="translate(220, {coverage_svg_h - 14})">
        <rect x="0" y="-9" width="10" height="10" rx="2" fill="#34d399"/><text x="15" y="0" fill="#94a3b8" font-size="11">Standard ({diff_counts["standard"]})</text>
        <rect x="115" y="-9" width="10" height="10" rx="2" fill="#6366f1"/><text x="130" y="0" fill="#94a3b8" font-size="11">Hard ({diff_counts["hard"]})</text>
        <rect x="205" y="-9" width="10" height="10" rx="2" fill="#f472b6"/><text x="220" y="0" fill="#94a3b8" font-size="11">Frontier ({diff_counts["frontier"]})</text>
      </g>
    </svg>'''

    # Suite jump pills & sections
    jump_pills = []
    suite_sections = []
    for sid in suite_order:
        stasks = by_suite.get(sid, [])
        if not stasks:
            continue
        meta = SUITE_METADATA[sid]
        accent, insp = SUITE_ACCENTS.get(sid, ("#6366f1", ""))
        jump_pills.append(
            f'<a href="#suite-{sid}" class="jump-pill" style="--accent:{accent}">'
            f'<span class="dot" style="background:{accent}"></span>{html.escape(meta["title"])} '
            f'<span class="cnt">{len(stasks)}</span></a>'
        )

        cards_html = []
        for t in stasks:
            diff_cls = {"standard": "diff-std", "hard": "diff-hard", "frontier": "diff-fr"}[t.difficulty]
            eval_badges = "".join(
                f'<span class="badge eval-{m}">{html.escape(m.upper())}</span>' for m in t.eval_modes
            )
            extra_badges = ""
            if t.multi_turn:
                extra_badges += f'<span class="badge eval-tools">MULTI-TURN ({t.max_turns}T)</span>'
            if t.input_images:
                extra_badges += '<span class="badge eval-vision">VISION PNG</span>'

            rubric_items = "".join(f"<li>{html.escape(r)}</li>" for r in t.rubric)
            search_blob = html.escape(
                f"{t.id} {t.title} {t.suite} {t.description} {t.inspiration} {t.artifact_type} {t.difficulty} {' '.join(t.tags)}".lower()
            )
            cards_html.append(f'''
              <article class="task-card" data-suite="{html.escape(t.suite)}" data-diff="{html.escape(t.difficulty)}" data-type="{html.escape(t.artifact_type)}" data-search="{search_blob}">
                <div class="task-visual">{_mini_svg_for_task(t, accent)}</div>
                <div class="task-content">
                  <div class="task-badges">
                    <span class="badge mono">{html.escape(t.id)}</span>
                    <span class="badge {diff_cls}">{html.escape(t.difficulty.upper())}</span>
                    <span class="badge type">{html.escape(t.artifact_type)}</span>
                    {eval_badges}{extra_badges}
                  </div>
                  <h3>{html.escape(t.title)}</h3>
                  <p class="task-desc">{html.escape(t.description)}</p>
                  <div class="insp"><b>Benchmark Inspiration:</b> {html.escape("Challenge for " + t.challenge_of if t.challenge_of else t.inspiration)}</div>

                  <div class="io-grid">
                    <div class="io-box"><div class="io-lbl">Input</div><div class="io-val">{html.escape(_describe_input(t))}</div></div>
                    <div class="io-box"><div class="io-lbl">Output Artifact</div><div class="io-val">{html.escape(_describe_output(t))}</div></div>
                    <div class="io-box io-full"><div class="io-lbl">Verification &amp; Scoring</div><div class="io-val">{html.escape(_describe_verification(t))}</div></div>
                  </div>

                  <div class="rubric-box">
                    <div class="io-lbl">Grading Rubric</div>
                    <ul>{rubric_items}</ul>
                  </div>

                  <details class="prompt-drawer">
                    <summary>Inspect Exact Prompt &amp; System Prompt</summary>
                    {f'<div class="prompt-label">System Prompt</div><pre>{html.escape(t.system_prompt.strip())}</pre>' if t.system_prompt.strip() else ''}
                    <div class="prompt-label">User Prompt</div>
                    <pre>{html.escape(t.prompt.strip())}</pre>
                  </details>
                </div>
              </article>
            ''')

        suite_sections.append(f'''
          <section id="suite-{html.escape(sid)}" class="suite-section" data-suite-section="{html.escape(sid)}">
            <div class="suite-header" style="border-left: 4px solid {accent};">
              <div>
                <div class="suite-eyebrow" style="color:{accent}">{html.escape(sid)} · {len(stasks)} Tasks · {html.escape(insp)}</div>
                <h2>{html.escape(meta["title"])}</h2>
                <p>{html.escape(meta["description"])}</p>
              </div>
            </div>
            <div class="task-grid">
              {"".join(cards_html)}
            </div>
          </section>
        ''')

    models_rows = "".join(
        f"<tr><td><b>{html.escape(m.name)}</b></td><td>{html.escape(m.label)}</td><td><code>{html.escape(m.provider)}</code></td>"
        f"<td><code>{html.escape(m.model)}</code></td><td>{'Yes' if m.capabilities.vision else 'No'}</td>"
        f"<td>{'Yes' if m.capabilities.tools else 'No'}</td><td>{m.capabilities.context_window:,}</td></tr>"
        for m in models.values()
    )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    doc_html = f'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TensorBench — TestSuite Architecture &amp; Visual Task Catalog ({len(tasks)} Tasks)</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 28 28' fill='none'%3E%3Crect width='28' height='28' rx='5' fill='%23f5f0e6'/%3E%3Crect x='2' y='2' width='24' height='24' rx='4' stroke='%23433126' stroke-width='1.8'/%3E%3Cline x1='7' y1='9' x2='21' y2='9' stroke='%23433126' stroke-width='2.2' stroke-linecap='square'/%3E%3Cline x1='14' y1='9' x2='14' y2='21' stroke='%23433126' stroke-width='2.2' stroke-linecap='square'/%3E%3Crect x='7.2' y='13.2' width='3.2' height='3.2' rx='0.6' fill='%23433126' opacity='0.45'/%3E%3Crect x='7.2' y='18' width='3.2' height='3.2' rx='0.6' fill='%23433126'/%3E%3Crect x='17.6' y='13.2' width='3.2' height='3.2' rx='0.6' fill='%23433126'/%3E%3Crect x='17.6' y='18' width='3.2' height='3.2' rx='0.6' fill='%23433126' opacity='0.45'/%3E%3C/svg%3E" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600;8..60,700&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --bg: #f5f0e6;
      --bg-elev: #ede6d6;
      --bg-card: #fbf8f1;
      --border: #d6ccba;
      --text: #1a1816;
      --muted: #5e564c;
      --accent: #433126;
      --cyan: #28557a;
      --green: #1f6f4a;
      --amber: #985a12;
      --pink: #7c3b52;
      --red: #a63228;
      --serif: "Source Serif 4", Georgia, serif;
      --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
      --sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0; background: var(--bg); color: var(--text);
      font-family: var(--sans); line-height: 1.55; -webkit-font-smoothing: antialiased;
    }}
    code {{ font-family: var(--mono); font-size: 0.88em; background: var(--bg-elev); padding: 1px 5px; border-radius: 4px; color: var(--accent); }}

    .hero {{
      background-color: var(--bg);
      background-image:
        linear-gradient(to right, rgba(214,204,186,0.38) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(214,204,186,0.38) 1px, transparent 1px);
      background-size: 28px 28px;
      border-bottom: 1px solid var(--border);
      padding: 40px 28px 34px;
    }}
    .wrap {{ max-width: 1400px; margin: 0 auto; }}
    .hero-tag {{
      display: inline-flex; align-items: center; gap: 8px; font-family: var(--mono); font-size: 11px; font-weight: 600;
      text-transform: uppercase; letter-spacing: 0.09em; color: var(--accent);
      background: var(--bg-card); border: 1px solid var(--border);
      padding: 4px 10px; border-radius: 5px; margin-bottom: 14px;
    }}
    h1 {{ font-family: var(--serif); margin: 0 0 10px; font-size: clamp(28px, 4vw, 40px); letter-spacing: -0.025em; line-height: 1.12; }}
    .hero-sub {{ max-width: 820px; color: var(--muted); font-size: 15px; margin: 0 0 24px; }}

    .stat-strip {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 10px; }}
    .stat-card {{
      background: var(--bg-card); border: 1px solid var(--border);
      border-radius: 8px; padding: 14px 16px;
    }}
    .stat-num {{ font-family: var(--serif); font-size: 28px; font-weight: 700; letter-spacing: -0.02em; color: var(--text) !important; }}
    .stat-lbl {{ font-family: var(--mono); font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.07em; margin-top: 3px; }}

    .main {{ padding: 28px 28px 80px; }}
    .section-block {{
      background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px;
      padding: 22px 24px; margin-bottom: 22px;
    }}
    .section-block h2 {{ font-family: var(--serif); margin: 0 0 6px; font-size: 20px; letter-spacing: -0.02em; }}
    .section-block .lead {{ margin: 0 0 16px; color: var(--muted); font-size: 13.5px; }}

    .diagram-grid {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 20px; }}
    @media (max-width: 1024px) {{ .diagram-grid {{ grid-template-columns: 1fr; }} }}

    .formula-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin-top: 14px; }}
    .fcard {{ background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }}
    .fcard h4 {{ font-family: var(--serif); margin: 0 0 6px; font-size: 14px; color: var(--accent); }}
    .fcard p {{ margin: 0; font-size: 12.5px; color: var(--muted); }}

    /* Filter Bar */
    .filter-bar {{
      position: sticky; top: 0; z-index: 40;
      background: rgba(245, 240, 230, 0.94); backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border); padding: 13px 28px;
    }}
    .filter-inner {{ max-width: 1400px; margin: 0 auto; display: flex; flex-direction: column; gap: 10px; }}
    .filter-controls {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
    .filter-controls input, .filter-controls select {{
      background: var(--bg-card); border: 1px solid var(--border); color: var(--text);
      padding: 7px 11px; border-radius: 6px; font-size: 13px; outline: none; font-family: var(--sans);
    }}
    .filter-controls input {{ flex: 1; min-width: 220px; }}
    .jump-row {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .jump-pill {{
      display: inline-flex; align-items: center; gap: 6px; text-decoration: none; color: var(--text);
      background: var(--bg-card); border: 1px solid var(--border); border-radius: 5px;
      padding: 4px 10px; font-size: 12px; font-weight: 500; transition: 0.15s;
    }}
    .jump-pill:hover {{ border-color: var(--accent); background: var(--bg-elev); }}
    .jump-pill .dot {{ width: 7px; height: 7px; border-radius: 50%; }}
    .jump-pill .cnt {{ font-family: var(--mono); font-size: 11px; color: var(--muted); }}

    /* Suite Sections & Task Cards */
    .suite-section {{ margin-top: 34px; scroll-margin-top: 120px; }}
    .suite-header {{
      background: var(--bg-card); border: 1px solid var(--border); border-radius: 8px;
      padding: 16px 20px; margin-bottom: 16px;
    }}
    .suite-eyebrow {{ font-family: var(--mono); font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; }}
    .suite-header h2 {{ font-family: var(--serif); margin: 4px 0; font-size: 21px; }}
    .suite-header p {{ margin: 0; font-size: 13.5px; color: var(--muted); }}

    .task-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(410px, 1fr)); gap: 16px; }}
    @media (max-width: 520px) {{ .task-grid {{ grid-template-columns: 1fr; }} }}
    .task-card {{
      background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px;
      overflow: hidden; display: flex; flex-direction: column;
    }}
    .task-visual {{
      height: 152px; background: #141210; border-bottom: 1px solid var(--border);
      display: flex; align-items: center; justify-content: center; overflow: hidden;
    }}
    .mini-svg {{ width: 100%; height: 100%; display: block; }}
    .task-img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
    .task-content {{ padding: 16px 18px; display: flex; flex-direction: column; gap: 10px; flex: 1; }}
    .task-badges {{ display: flex; gap: 5px; flex-wrap: wrap; }}
    .badge {{
      font-family: var(--mono); font-size: 10.5px; font-weight: 600; padding: 2px 7px; border-radius: 4px;
      background: var(--bg-elev); border: 1px solid var(--border); color: var(--muted);
    }}
    .badge.mono {{ font-family: var(--mono); color: var(--text); }}
    .badge.diff-std {{ background: #e4f1ea; border-color: #a9d2bc; color: var(--green); }}
    .badge.diff-hard {{ background: #f7ebd7; border-color: #deb985; color: var(--amber); }}
    .badge.diff-fr {{ background: #f6e2df; border-color: #dca69f; color: var(--red); }}
    .badge.type {{ color: var(--cyan); border-color: #adc5d8; background: #e3ecf3; }}
    .badge.eval-auto {{ color: var(--green); }}
    .badge.eval-render {{ color: var(--cyan); }}
    .badge.eval-judge {{ color: var(--amber); }}
    .badge.eval-tools {{ color: var(--cyan); background: #e3ecf3; }}
    .badge.eval-vision {{ color: var(--green); background: #e4f1ea; }}

    .task-content h3 {{ font-family: var(--serif); margin: 0; font-size: 17px; line-height: 1.25; }}
    .task-desc {{ margin: 0; font-size: 13px; color: var(--text); }}
    .insp {{ font-size: 12px; color: var(--muted); }}

    .io-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
    .io-box {{ background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; }}
    .io-full {{ grid-column: 1 / -1; }}
    .io-lbl {{ font-family: var(--mono); font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 3px; }}
    .io-val {{ font-size: 12px; color: var(--text); line-height: 1.4; }}

    .rubric-box {{ background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 8px 11px; }}
    .rubric-box ul {{ margin: 4px 0 0; padding-left: 16px; font-size: 12px; color: var(--muted); }}
    .rubric-box li {{ margin-bottom: 3px; }}

    .prompt-drawer {{ margin-top: auto; border-top: 1px solid var(--border); padding-top: 8px; }}
    .prompt-drawer summary {{ cursor: pointer; font-size: 12px; font-weight: 600; color: var(--accent); }}
    .prompt-label {{ font-family: var(--mono); font-size: 10px; text-transform: uppercase; color: var(--muted); margin: 8px 0 4px; font-weight: 600; }}
    .prompt-drawer pre {{
      margin: 0; background: var(--bg-elev); border: 1px solid var(--border); border-radius: 6px;
      padding: 10px; font-family: var(--mono); font-size: 11px; color: var(--text);
      max-height: 240px; overflow: auto; white-space: pre-wrap;
    }}

    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ font-family: var(--mono); background: var(--bg-elev); color: var(--muted); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em; }}
    .cmd-pre {{
      background: var(--bg-elev); border: 1px solid var(--border); border-radius: 8px;
      padding: 14px 16px; font-family: var(--mono); font-size: 12.5px; color: var(--text); overflow-x: auto;
    }}
    footer {{ text-align: center; color: var(--muted); font-size: 12px; padding: 24px; border-top: 1px solid var(--border); }}
    .hidden {{ display: none !important; }}
  </style>
</head>
<body>
  <header class="hero">
    <div class="wrap">
      <div class="hero-tag">TensorBench · Technical Reference &amp; Visual Catalog</div>
      <h1>TensorBench TestSuite Documentation</h1>
      <p class="hero-sub">
        A complete visual specification of all <b>{len(tasks)} curated tasks</b> across <b>{len(by_suite)} capability suites</b> —
        spanning Code-to-Image (BrushArena, SVG, ShaderBench), Code-to-Music (TuneLM Strudel, Web Audio), Web &amp; Game Dev,
        Anti-Heuristic Logic, Frontier Math, Software Engineering, Multi-Turn Agentic Tool Use, Long-Context Root-Cause Analysis,
        Autonomous Abstention, and Multimodal Vision.
      </p>
      <div class="stat-strip">
        <div class="stat-card"><div class="stat-num" style="color:var(--cyan)">{len(by_suite)}</div><div class="stat-lbl">Capability Suites</div></div>
        <div class="stat-card"><div class="stat-num" style="color:#fff">{len(tasks)}</div><div class="stat-lbl">Curated Tasks</div></div>
        <div class="stat-card"><div class="stat-num" style="color:var(--green)">{auto_count}</div><div class="stat-lbl">Deterministic Auto Tests</div></div>
        <div class="stat-card"><div class="stat-num" style="color:var(--amber)">{render_count}</div><div class="stat-lbl">Playwright Browser Tasks</div></div>
        <div class="stat-card"><div class="stat-num" style="color:var(--pink)">{judge_count}</div><div class="stat-lbl">VLM / LLM Judge Tasks</div></div>
        <div class="stat-card"><div class="stat-num" style="color:#a78bfa">{multi_turn_count} / {vision_count}</div><div class="stat-lbl">Multi-Turn / Vision</div></div>
      </div>
    </div>
  </header>

  <!-- STICKY SEARCH & QUICK-JUMP -->
  <div class="filter-bar">
    <div class="filter-inner">
      <div class="filter-controls">
        <input id="searchBox" type="search" placeholder="Search tasks by name, ID, benchmark (BrushArena, TuneLM, SimpleBench, BFCL, Terminal-Bench)..." />
        <select id="diffFilter">
          <option value="all">All Difficulties</option>
          <option value="standard">Standard ({diff_counts["standard"]})</option>
          <option value="hard">Hard ({diff_counts["hard"]})</option>
          <option value="frontier">Frontier ({diff_counts["frontier"]})</option>
        </select>
        <select id="typeFilter">
          <option value="all">All Output Types</option>
          <option value="html">HTML / Canvas / Three.js</option>
          <option value="p5js">p5.js</option>
          <option value="svg">SVG</option>
          <option value="glsl">GLSL Shader</option>
          <option value="strudel">Strudel Music</option>
          <option value="python">Python</option>
          <option value="json">Structured JSON</option>
          <option value="tool_calls">Tool Calls</option>
          <option value="text">Prose / Multi-Turn Text</option>
        </select>
        <span id="matchCount" style="font-size:12px; color:var(--muted); font-family:var(--mono);">Showing {len(tasks)} / {len(tasks)} tasks</span>
      </div>
      <div class="jump-row">{"".join(jump_pills)}</div>
    </div>
  </div>

  <main class="main wrap">
    <!-- SECTION 1: SYSTEM ARCHITECTURE BLOCK DIAGRAM -->
    <div class="section-block">
      <h2>1. End-to-End Harness Architecture &amp; 3-Tier Evaluation Pipeline</h2>
      <p class="lead">Every model runs through an identical isolated execution, extraction, rendering, and verification pipeline with full latency, TTFT, tokens/sec, and reasoning-vs-answer token telemetry.</p>
      <svg viewBox="0 0 1240 310" style="width:100%; height:auto; background:#090d16; border:1px solid var(--border); border-radius:12px;">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
          </marker>
        </defs>
        <!-- Column 1: Models -->
        <rect x="20" y="24" width="210" height="262" rx="12" fill="#111827" stroke="#38bdf8" stroke-width="1.6"/>
        <text x="125" y="48" fill="#38bdf8" font-size="12" font-weight="700" text-anchor="middle">MODELS REGISTRY (models/*)</text>
        <rect x="34" y="64" width="182" height="38" rx="7" fill="#182235" stroke="#2a3b59"/>
        <text x="125" y="87" fill="#e2e8f0" font-size="11.5" text-anchor="middle">OpenAI-Compat (Sabi, vLLM, GPT)</text>
        <rect x="34" y="112" width="182" height="38" rx="7" fill="#182235" stroke="#2a3b59"/>
        <text x="125" y="135" fill="#e2e8f0" font-size="11.5" text-anchor="middle">Native Gemini REST (Neon, Pro)</text>
        <rect x="34" y="160" width="182" height="38" rx="7" fill="#182235" stroke="#2a3b59"/>
        <text x="125" y="183" fill="#e2e8f0" font-size="11.5" text-anchor="middle">Native Anthropic Messages API</text>
        <rect x="34" y="208" width="182" height="38" rx="7" fill="#182235" stroke="#2a3b59"/>
        <text x="125" y="231" fill="#e2e8f0" font-size="11.5" text-anchor="middle">Custom Python adapter.py</text>
        <text x="125" y="272" fill="#8fa1bf" font-size="10" text-anchor="middle">Per-model config.yaml + .env.local</text>

        <!-- Column 2: Async Runner -->
        <rect x="275" y="24" width="235" height="262" rx="12" fill="#111827" stroke="#6366f1" stroke-width="1.6"/>
        <text x="392" y="48" fill="#a5b4fc" font-size="12" font-weight="700" text-anchor="middle">ASYNC RUNNER &amp; EXTRACTOR</text>
        <rect x="291" y="64" width="203" height="44" rx="7" fill="#1a1f38" stroke="#394075"/>
        <text x="392" y="83" fill="#e2e8f0" font-size="11" font-weight="700" text-anchor="middle">Multimodal &amp; Dynamic Prompts</text>
        <text x="392" y="99" fill="#94a3b8" font-size="10" text-anchor="middle">Text · Vision PNGs · 30K Doc Gen</text>
        <rect x="291" y="118" width="203" height="44" rx="7" fill="#1a1f38" stroke="#394075"/>
        <text x="392" y="137" fill="#e2e8f0" font-size="11" font-weight="700" text-anchor="middle">Multi-Turn Tool Sandbox + pass@k</text>
        <text x="392" y="153" fill="#94a3b8" font-size="10" text-anchor="middle">Mock APIs · Pytest · Repo FS · N Trials</text>
        <rect x="291" y="172" width="203" height="44" rx="7" fill="#1a1f38" stroke="#394075"/>
        <text x="392" y="191" fill="#e2e8f0" font-size="11" font-weight="700" text-anchor="middle">Artifact Extractor &amp; Auto-Wrapper</text>
        <text x="392" y="207" fill="#94a3b8" font-size="10" text-anchor="middle">HTML · SVG · p5 · GLSL · strudel.cc · Py</text>
        <rect x="291" y="226" width="203" height="44" rx="7" fill="#1a1f38" stroke="#394075"/>
        <text x="392" y="245" fill="#fbbf24" font-size="11" font-weight="700" text-anchor="middle">Streaming Telemetry</text>
        <text x="392" y="261" fill="#94a3b8" font-size="10" text-anchor="middle">TTFT · tok/s · Think vs Answer · TRUNC</text>

        <!-- Column 3: 3-Tier Verifiers -->
        <rect x="555" y="24" width="335" height="262" rx="12" fill="#111827" stroke="#34d399" stroke-width="1.6"/>
        <text x="722" y="48" fill="#34d399" font-size="12" font-weight="700" text-anchor="middle">3-TIER EVALUATION PIPELINE</text>
        <rect x="571" y="64" width="303" height="62" rx="8" fill="#112420" stroke="#225747"/>
        <text x="583" y="84" fill="#34d399" font-size="11.5" font-weight="700">Tier 1: Deterministic Auto Verifiers (Free)</text>
        <text x="583" y="101" fill="#cbd5e1" font-size="10.5">Pytest sandboxes · Exact math · State machines</text>
        <text x="583" y="116" fill="#cbd5e1" font-size="10.5">Node.js Strudel syntax/contracts · Tool schemas</text>

        <rect x="571" y="136" width="303" height="62" rx="8" fill="#122132" stroke="#254c73"/>
        <text x="583" y="156" fill="#38bdf8" font-size="11.5" font-weight="700">Tier 1b: Playwright Headless Browser</text>
        <text x="583" y="173" fill="#cbd5e1" font-size="10.5">Desktop · Frame 2 (+1.4s) · Mobile (390px)</text>
        <text x="583" y="188" fill="#cbd5e1" font-size="10.5">Captures JS console/page errors &amp; non-blank DOM/canvas</text>

        <rect x="571" y="208" width="303" height="62" rx="8" fill="#24182e" stroke="#5b347a"/>
        <text x="583" y="228" fill="#f472b6" font-size="11.5" font-weight="700">Tier 2: Multimodal VLM Judge Panel</text>
        <text x="583" y="245" fill="#cbd5e1" font-size="10.5">Gemini 4 Neon inspects rendered PNGs + rubric (0–10)</text>
        <text x="583" y="260" fill="#cbd5e1" font-size="10.5">Subjective-only default saves cost on auto-graded tasks</text>

        <!-- Column 4: Outputs & Studio -->
        <rect x="935" y="24" width="285" height="262" rx="12" fill="#111827" stroke="#fbbf24" stroke-width="1.6"/>
        <text x="1077" y="48" fill="#fbbf24" font-size="12" font-weight="700" text-anchor="middle">INTERACTIVE STUDIO &amp; EXPORT</text>
        <rect x="951" y="64" width="253" height="46" rx="7" fill="#201d15" stroke="#59481f"/>
        <text x="1077" y="84" fill="#fef3c7" font-size="11.5" font-weight="700" text-anchor="middle">Model Showcase Gallery</text>
        <text x="1077" y="100" fill="#cbd5e1" font-size="10" text-anchor="middle">Live iframes · Strudel REPL · Think Trace</text>
        <rect x="951" y="120" width="253" height="46" rx="7" fill="#201d15" stroke="#59481f"/>
        <text x="1077" y="140" fill="#fef3c7" font-size="11.5" font-weight="700" text-anchor="middle">Pareto Efficiency &amp; Matrix</text>
        <text x="1077" y="156" fill="#cbd5e1" font-size="10" text-anchor="middle">Score vs Output Tokens · Score vs Latency</text>
        <rect x="951" y="176" width="253" height="46" rx="7" fill="#201d15" stroke="#59481f"/>
        <text x="1077" y="196" fill="#fef3c7" font-size="11.5" font-weight="700" text-anchor="middle">Side-by-Side Blind Arena</text>
        <text x="1077" y="212" fill="#cbd5e1" font-size="10" text-anchor="middle">Anonymous A/B voting → Live Elo Ratings</text>
        <rect x="951" y="232" width="253" height="38" rx="7" fill="rgba(99,102,241,0.22)" stroke="#6366f1"/>
        <text x="1077" y="255" fill="#e0e7ff" font-size="11" font-weight="700" text-anchor="middle">harness export-static → GitHub / Vercel / X</text>

        <!-- Arrows -->
        <line x1="230" y1="155" x2="273" y2="155" stroke="#64748b" stroke-width="2.2" marker-end="url(#arrow)"/>
        <line x1="510" y1="155" x2="553" y2="155" stroke="#64748b" stroke-width="2.2" marker-end="url(#arrow)"/>
        <line x1="890" y1="155" x2="933" y2="155" stroke="#64748b" stroke-width="2.2" marker-end="url(#arrow)"/>
      </svg>
    </div>

    <!-- SECTION 2: COVERAGE & METRICS -->
    <div class="diagram-grid">
      <div class="section-block">
        <h2>2. Suite Coverage &amp; Difficulty Distribution</h2>
        <p class="lead">Balanced progression from baseline sanity checks (Standard) to multi-step engineering (Hard) and more demanding cases (Frontier).</p>
        {coverage_svg}
      </div>

      <div class="section-block">
        <h2>3. Metrics, Telemetry &amp; Scoring Formula</h2>
        <p class="lead">Every <code>result.json</code> records objective pass/fail, visual health, VLM rubric scores, and efficiency metrics.</p>
        <div class="formula-cards">
          <div class="fcard">
            <h4>Combined Final Score (0–100%)</h4>
            <p>Objective tasks weight <b>Deterministic Verifier (100%)</b>. Visual scores require a rendered screenshot and vision judge. Blank renders earn zero. Runtime errors or failed control checks cap the score at 50%.</p>
          </div>
          <div class="fcard">
            <h4>Token Efficiency Telemetry</h4>
            <p>Separates <b>Reasoning Tokens</b> (<code>&lt;think&gt;</code> / <code>reasoning_content</code>) from <b>Answer Tokens</b>, flags <code>TRUNC</code> when hitting <code>max_tokens</code>, and plots Pareto curves.</p>
          </div>
          <div class="fcard">
            <h4>Speed &amp; Latency</h4>
            <p>Captures streaming <b>TTFT</b> (Time-to-First-Token), total end-to-end latency, and decode throughput in <b>tokens/sec</b>.</p>
          </div>
          <div class="fcard">
            <h4>Consistency (<code>--trials N</code>) &amp; Elo</h4>
            <p>Multi-trial runs compute <b>Mean ± StdDev</b> and <b>pass@k</b> rate; Studio Blind Arena computes <b>Bradley-Terry / Elo</b> ratings (K=24).</p>
          </div>
        </div>
      </div>
    </div>

    <!-- SECTION 3: REGISTERED MODELS -->
    <div class="section-block">
      <h2>4. Currently Configured Models &amp; Judges (<code>models/*</code>)</h2>
      <p class="lead">Drop any new model folder into <code>models/&lt;Name&gt;/</code> with a <code>config.yaml</code> (and optional custom <code>adapter.py</code>).</p>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>Folder Name</th><th>Display Name</th><th>Provider</th><th>Model ID</th><th>Vision</th><th>Tools</th><th>Context</th></tr></thead>
          <tbody>{models_rows}</tbody>
        </table>
      </div>
    </div>

    <!-- SECTION 4: FULL VISUAL CATALOG -->
    <div id="catalogRoot">
      {"".join(suite_sections)}
    </div>

    <!-- SECTION 5: CLI COMMAND REFERENCE -->
    <div class="section-block" style="margin-top:38px;">
      <h2>5. Quick CLI &amp; Showcase Workflow</h2>
      <p class="lead">Re-generate this documentation page anytime after adding new tasks via <code>uv run harness docs</code>.</p>
      <pre class="cmd-pre"># Inspect all registered models and all {len(tasks)} tasks
uv run harness list

# Run visual/creative/web/game/vision suites with Playwright + Gemini 4 Neon VLM Judge
uv run harness run --models SabiNoema1.5 --suites creative_image,creative_music,webdev,gamedev,vision --browser --judge Gemini4NeonJudge --concurrency 3

# Run deterministic suites with 3-trial pass@k consistency (0 judge cost)
uv run harness run --models SabiNoema1.5 --suites logic,math,coding,agentic_tools,long_context_factuality,writing_robustness --trials 3 --concurrency 3

# Launch the Interactive Studio (Showcase, Pareto Frontier, Strudel Player, Blind Arena &amp; Elo)
uv run harness serve --port 8000

# Export static X/Twitter-shareable demo site &amp; regenerate this HTML catalog
uv run harness export-static --run latest_merged --out dist_showcase
uv run harness docs</pre>
    </div>
  </main>

  <footer>
    Generated automatically from <code>suites/*/*/task.yaml</code> on {generated_at} · TensorBench Frontier Evaluation Suite
  </footer>

  <script>
    const searchBox = document.getElementById("searchBox");
    const diffFilter = document.getElementById("diffFilter");
    const typeFilter = document.getElementById("typeFilter");
    const matchCount = document.getElementById("matchCount");
    const cards = Array.from(document.querySelectorAll(".task-card"));
    const sections = Array.from(document.querySelectorAll(".suite-section"));

    function applyFilters() {{
      const q = searchBox.value.trim().toLowerCase();
      const d = diffFilter.value;
      const t = typeFilter.value;
      let visible = 0;

      cards.forEach((card) => {{
        const okQ = !q || card.dataset.search.includes(q);
        const okD = d === "all" || card.dataset.diff === d;
        const okT = t === "all" || card.dataset.type === t;
        const show = okQ && okD && okT;
        card.classList.toggle("hidden", !show);
        if (show) visible++;
      }});

      sections.forEach((sec) => {{
        const anyVis = sec.querySelector(".task-card:not(.hidden)") !== null;
        sec.classList.toggle("hidden", !anyVis);
      }});

      matchCount.textContent = `Showing ${{visible}} / ${{cards.length}} tasks`;
    }}

    searchBox.addEventListener("input", applyFilters);
    diffFilter.addEventListener("change", applyFilters);
    typeFilter.addEventListener("change", applyFilters);
  </script>
</body>
</html>
'''
    return doc_html


def generate_html_catalog(out_path: Path | None = None) -> Path:
    out_path = out_path or (ROOT_DIR / "docs" / "testsuite_catalog.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_html_catalog(), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = generate_html_catalog()
    print(f"Generated visual HTML TestSuite catalog: {p} ({p.stat().st_size:,} bytes)")
