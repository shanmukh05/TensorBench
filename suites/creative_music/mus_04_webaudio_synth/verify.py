from __future__ import annotations

import json
import re
import subprocess
from typing import Any

from harness.models_schema import VerificationResult


def _extract_inline_scripts(html: str) -> list[str]:
    scripts: list[str] = []
    for attrs, body in re.findall(r"<script([^>]*)>(.*?)</script>", html, re.I | re.S):
        if re.search(r"\bsrc\s*=", attrs, re.I):
            continue
        if body.strip():
            scripts.append(body)
    return scripts


def _check_js_syntax(js_code: str) -> tuple[bool, str]:
    helper = (
        "const vm = require('vm');\n"
        "let src = '';\n"
        "process.stdin.on('data', d => src += d);\n"
        "process.stdin.on('end', () => {\n"
        "  try {\n"
        "    new vm.Script(src, { filename: 'synth.js' });\n"
        "    process.stdout.write(JSON.stringify({ ok: true }));\n"
        "  } catch (e) {\n"
        "    process.stdout.write(JSON.stringify({ ok: false, error: e.message }));\n"
        "  }\n"
        "});\n"
    )
    try:
        proc = subprocess.run(["node", "-e", helper], input=js_code, text=True, capture_output=True, timeout=10)
        if proc.stdout.strip():
            data = json.loads(proc.stdout.strip())
            return bool(data.get("ok")), str(data.get("error", ""))
        return False, proc.stderr.strip() or "Node returned no output"
    except Exception as exc:
        return False, str(exc)


def verify(artifact: str = "", **_: Any) -> VerificationResult:
    html = (artifact or "").strip()
    if len(html) < 300:
        return VerificationResult(
            verifier="webaudio_synth_check",
            passed=False,
            score=0.0,
            summary="Empty or trivially short HTML artifact",
        )

    low = html.lower()
    js = "\n;\n".join(_extract_inline_scripts(html))
    js_ok, js_err = _check_js_syntax(js) if js.strip() else (False, "No inline <script> found")

    # Strip JS comments for accurate DSP checks
    js_clean = re.sub(r"//[^\n]*|/\*.*?\*/", " ", js, flags=re.S)

    has_audio_ctx = bool(re.search(r"\b(?:AudioContext|webkitAudioContext)\b", js_clean)) and bool(
        re.search(r"\.resume\s*\(", js_clean)
    )
    has_biquad = bool(re.search(r"\bcreateBiquadFilter\s*\(", js_clean))
    has_clickfree_adsr = (
        bool(re.search(r"\b(?:linearRampToValueAtTime|exponentialRampToValueAtTime)\s*\(", js_clean))
        and bool(re.search(r"\b(?:setValueAtTime|cancelScheduledValues)\s*\(", js_clean))
    )
    has_master_fx = bool(re.search(r"\bcreateDelay\s*\(", js_clean)) and bool(
        re.search(r"\b(?:createDynamicsCompressor|createWaveShaper)\s*\(", js_clean)
    )
    has_noise_drums = bool(re.search(r"\bcreateBuffer\s*\(", js_clean)) and bool(
        re.search(r"\bcreateBufferSource\s*\(", js_clean)
    )
    has_lfo_matrix = bool(re.search(r"\blfo\b", js_clean, re.I)) and (
        sum(1 for term in ("cutoff", "filter", "pitch", "vibrato", "detune", "tremolo", "amp", "gain") if term in low) >= 4
    )
    # Lookahead scheduler: while loop comparing a next-note timestamp against currentTime + lookahead (direct or cached)
    has_lookahead_scheduler = bool(
        re.search(r"while\s*\([^)]*<\s*[^)]*currentTime\s*\+", js_clean)
        or re.search(r"while\s*\([^)]*currentTime\s*\+[^)]*>", js_clean)
        or (
            "currentTime" in js_clean
            and bool(re.search(r"\b(?:nextNoteTime|nextStepTime|nextTime|scheduleAhead)\b", js_clean, re.I))
            and bool(re.search(r"while\s*\([^)]*<[^)]*\+", js_clean))
        )
    )
    has_dual_analyser = (
        bool(re.search(r"\bcreateAnalyser\s*\(", js_clean))
        and bool(re.search(r"\bget(?:Byte|Float)TimeDomainData\s*\(", js_clean))
        and bool(re.search(r"\bget(?:Byte|Float)FrequencyData\s*\(", js_clean))
    )
    has_dom_ids = all(
        bool(re.search(rf"""\bid\s*=\s*["']{dom_id}["']""", html))
        for dom_id in ("btn-play", "btn-preset", "preset-name", "btn-viz-mode")
    )
    has_presets = all(
        p in low for p in ("synthwave drive", "acid warehouse", "ambient pulse")
    )
    has_keyboard_input = bool(re.search(r"\bkeydown\b", js_clean)) and bool(re.search(r"\bkeyup\b", js_clean))

    checks = {
        "js_syntax_ok": js_ok,
        "audiocontext_and_resume": has_audio_ctx,
        "biquad_filter_node": has_biquad,
        "clickfree_adsr_ramps": has_clickfree_adsr,
        "master_delay_and_compressor": has_master_fx,
        "synthesized_noise_drums": has_noise_drums,
        "lfo_modulation_matrix": has_lfo_matrix,
        "lookahead_audio_scheduler": has_lookahead_scheduler,
        "dual_oscilloscope_fft_analyser": has_dual_analyser,
        "required_dom_ids": has_dom_ids,
        "three_named_presets": has_presets,
        "computer_keyboard_playable": has_keyboard_input,
    }

    passed_count = sum(1 for v in checks.values() if v)
    total = len(checks)
    score = round(passed_count / total, 3) if js_ok else 0.0
    passed = all(checks.values())
    failed = [k for k, v in checks.items() if not v]

    summary = (
        f"Web Audio synth & lookahead sequencer passed ({passed_count}/{total})"
        if passed
        else f"Failed {len(failed)}/{total}: {', '.join(failed)}" + (f" ({js_err})" if js_err else "")
    )
    return VerificationResult(
        verifier="webaudio_synth_check",
        passed=passed,
        score=score,
        summary=summary,
        details={"checks": checks, "js_error": js_err, "chars": len(html)},
    )
