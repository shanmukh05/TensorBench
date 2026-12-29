"""Extract runnable artifacts (HTML, SVG, p5.js, GLSL, Strudel, Python, JSON) from LLM outputs."""

from __future__ import annotations

import base64
import json
import re
import urllib.parse
from pathlib import Path

from harness.models_schema import ArtifactType

CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
SVG_TAG_RE = re.compile(r"(<svg\b[^>]*>.*</svg>)", re.DOTALL | re.IGNORECASE)
HTML_DOC_RE = re.compile(r"(<!DOCTYPE html.*</html>|<html\b[^>]*>.*</html>)", re.DOTALL | re.IGNORECASE)


def find_code_blocks(text: str) -> list[tuple[str, str]]:
    """Return list of (lang, code) pairs from markdown code fences."""
    return [(lang.strip().lower(), body.strip()) for lang, body in CODE_FENCE_RE.findall(text or "")]


def wrap_p5js_as_html(js_code: str, title: str = "p5.js Sketch") -> str:
    """Wrap raw p5.js JS code in a self-contained HTML page."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/p5.js/1.11.2/p5.min.js"></script>
  <style>
    html, body {{ margin: 0; padding: 0; background: #0b0d12; display: flex; justify-content: center; align-items: center; min-height: 100vh; overflow: hidden; }}
    canvas {{ display: block; box-shadow: 0 12px 48px rgba(0,0,0,0.6); }}
  </style>
</head>
<body>
<script>
{js_code}
</script>
</body>
</html>
"""


def wrap_glsl_as_html(frag_shader: str, title: str = "GLSL Fragment Shader") -> str:
    """Wrap a standalone GLSL fragment shader in a self-contained WebGL2 fullscreen runner."""
    shader_json = json.dumps(frag_shader)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{title}</title>
  <style>
    html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; background: #000; overflow: hidden; }}
    canvas {{ width: 100vw; height: 100vh; display: block; }}
    #err {{ position: fixed; top: 12px; left: 12px; right: 12px; background: rgba(180,20,20,0.92); color: #fff; font: 13px monospace; padding: 12px; white-space: pre-wrap; display: none; border-radius: 8px; }}
  </style>
</head>
<body>
<canvas id="glcanvas"></canvas>
<div id="err"></div>
<script>
const canvas = document.getElementById('glcanvas');
const errBox = document.getElementById('err');
const fragSource = {shader_json};
const isGL2 = fragSource.includes('#version 300 es');
const gl = canvas.getContext(isGL2 ? 'webgl2' : 'webgl');
if (!gl) {{ errBox.style.display = 'block'; errBox.textContent = 'WebGL unavailable'; throw new Error('WebGL unavailable'); }}

const vertSource = isGL2
  ? `#version 300 es
in vec2 position;
void main() {{ gl_Position = vec4(position, 0.0, 1.0); }}`
  : `attribute vec2 position;
void main() {{ gl_Position = vec4(position, 0.0, 1.0); }}`;

function compile(type, src) {{
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {{
    const log = gl.getShaderInfoLog(s);
    errBox.style.display = 'block';
    errBox.textContent = 'Shader compile error:\\n' + log;
    console.error('Shader compile error:', log);
    throw new Error(log);
  }}
  return s;
}}

const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vertSource));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fragSource));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {{
  const log = gl.getProgramInfoLog(prog);
  errBox.style.display = 'block';
  errBox.textContent = log;
  throw new Error(log);
}}
gl.useProgram(prog);
const buf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, buf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, -1,1, 1,-1, 1,1]), gl.STATIC_DRAW);
const loc = gl.getAttribLocation(prog, 'position');
gl.enableVertexAttribArray(loc);
gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

const uRes = gl.getUniformLocation(prog, 'u_resolution') || gl.getUniformLocation(prog, 'iResolution');
const uTime = gl.getUniformLocation(prog, 'u_time') || gl.getUniformLocation(prog, 'iTime');
const uMouse = gl.getUniformLocation(prog, 'u_mouse') || gl.getUniformLocation(prog, 'iMouse');
let mouse = [0, 0];
window.addEventListener('mousemove', e => {{ mouse = [e.clientX, canvas.height - e.clientY]; }});

function resize() {{
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
  gl.viewport(0, 0, canvas.width, canvas.height);
}}
window.addEventListener('resize', resize);
resize();

const start = performance.now();
function frame(now) {{
  const t = (now - start) * 0.001;
  if (uRes) gl.uniform2f(uRes, canvas.width, canvas.height);
  if (uTime) gl.uniform1f(uTime, t);
  if (uMouse) gl.uniform2f(uMouse, mouse[0], mouse[1]);
  gl.drawArrays(gl.TRIANGLES, 0, 6);
  requestAnimationFrame(frame);
}}
requestAnimationFrame(frame);
</script>
</body>
</html>
"""


def build_strudel_url(code: str) -> str:
    """Build a direct playable Strudel REPL URL (`https://strudel.cc/#<base64>`)."""
    encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
    return f"https://strudel.cc/#{urllib.parse.quote(encoded, safe='')}"


def wrap_svg_as_html(svg_code: str, title: str = "SVG Render") -> str:
    # Extract viewBox aspect ratio so SVGs without explicit width/height never collapse to 0x0 in flex/grid containers.
    vb = re.search(r'viewBox\s*=\s*["\']\s*[-+]?[\d.]+\s+[-+]?[\d.]+\s+([\d.]+)\s+([\d.]+)\s*["\']', svg_code, re.I)
    if vb:
        w, h = float(vb.group(1)), float(vb.group(2))
        ratio = w / max(h, 1.0)
        size_css = f"width: min(94vw, calc(90vh * {ratio:.4f})); height: auto; aspect-ratio: {w:g} / {h:g};"
    else:
        size_css = "width: 92vw; height: 90vh;"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{title}</title>
  <style>
    html, body {{ margin: 0; padding: 16px; width: 100%; height: 100vh; box-sizing: border-box; background: #0f131a; display: grid; place-items: center; overflow: hidden; }}
    svg {{ {size_css} display: block; background: #ffffff; border-radius: 12px; box-shadow: 0 16px 48px rgba(0,0,0,0.45); }}
  </style>
</head>
<body>
{svg_code}
</body>
</html>
"""


def extract_artifact(raw_text: str, artifact_type: ArtifactType) -> tuple[str, str]:
    """Extract the primary artifact and recommended file extension from model output."""
    text = (raw_text or "").strip()
    if not text:
        return "", ".txt"
    blocks = find_code_blocks(text)

    if artifact_type == "html":
        for lang, code in blocks:
            if lang in ("html", "htm") or "<html" in code.lower() or "<!doctype" in code.lower():
                return code, ".html"
        m = HTML_DOC_RE.search(text)
        if m:
            return m.group(1).strip(), ".html"
        if blocks:
            return max(blocks, key=lambda b: len(b[1]))[1], ".html"
        return text, ".html"

    if artifact_type == "p5js":
        for lang, code in blocks:
            if lang in ("html", "htm") or "<html" in code.lower() or "<!doctype" in code.lower():
                return code, ".html"
        for lang, code in blocks:
            if lang in ("js", "javascript", "p5", "p5js"):
                return wrap_p5js_as_html(code), ".html"
        if "<html" in text.lower():
            m = HTML_DOC_RE.search(text)
            if m:
                return m.group(1).strip(), ".html"
        if blocks:
            return wrap_p5js_as_html(max(blocks, key=lambda b: len(b[1]))[1]), ".html"
        return wrap_p5js_as_html(text), ".html"

    if artifact_type == "glsl":
        if HTML_DOC_RE.fullmatch(text):
            return text, ".html"
        for lang, code in blocks:
            if lang in ("html", "htm") or "<html" in code.lower() or "<!doctype" in code.lower():
                return code, ".html"
        for lang, code in blocks:
            if lang in ("glsl", "frag", "shader", "c", ""):
                return wrap_glsl_as_html(code), ".html"
        if blocks:
            return wrap_glsl_as_html(max(blocks, key=lambda b: len(b[1]))[1]), ".html"
        return wrap_glsl_as_html(text), ".html"

    if artifact_type == "svg":
        for lang, code in blocks:
            if lang in ("svg", "xml", "html") and "<svg" in code.lower():
                m = SVG_TAG_RE.search(code)
                return (m.group(1).strip() if m else code), ".svg"
        m = SVG_TAG_RE.search(text)
        if m:
            return m.group(1).strip(), ".svg"
        if blocks:
            return blocks[0][1], ".svg"
        return text, ".svg"

    if artifact_type == "strudel":
        for lang, code in blocks:
            if lang in ("strudel", "js", "javascript", "tidal", ""):
                return code, ".strudel.js"
        if blocks:
            return max(blocks, key=lambda b: len(b[1]))[1], ".strudel.js"
        return text, ".strudel.js"

    if artifact_type == "python":
        py_blocks = [code for lang, code in blocks if lang in ("python", "py")]
        if py_blocks:
            return max(py_blocks, key=len), ".py"
        if blocks:
            return max(blocks, key=lambda b: len(b[1]))[1], ".py"
        return text, ".py"

    if artifact_type == "json":
        for lang, code in blocks:
            if lang == "json":
                return code, ".json"
        # Try finding outermost JSON object or array
        for start_ch, end_ch in (("{", "}"), ("[", "]")):
            s = text.find(start_ch)
            e = text.rfind(end_ch)
            if s != -1 and e != -1 and e > s:
                candidate = text[s : e + 1]
                try:
                    json.loads(candidate)
                    return candidate, ".json"
                except json.JSONDecodeError:
                    pass
        if blocks:
            return blocks[0][1], ".json"
        return text, ".json"

    # text / tool_calls
    return text, ".txt"


def save_artifact(artifact: str, ext: str, output_dir: Path, artifact_type: ArtifactType) -> Path:
    """Persist extracted artifact (plus preview HTML for SVGs)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"artifact{ext}"
    path.write_text(artifact, encoding="utf-8")
    if artifact_type == "svg":
        (output_dir / "preview.html").write_text(wrap_svg_as_html(artifact), encoding="utf-8")
    return path
