import { ChevronRight, ChevronLeft } from "lucide-preact";
export function Figure({ rows, focus, select }) {
  const idx = rows.findIndex((m) => m.name === focus),
    current = rows[idx];
  const step = 300 / rows.length;
  function block(m, i) {
    const d = step - 3,
      w = 147,
      x = rowX(i),
      y = 198 + step * i * 0.44,
      h = m.score * 1.51,
      top = y - h;
    const palette =
      i === idx
        ? ["#f98da1", "#c7345f", "#80203e"]
        : ["#517565", "#245241", "#142f25"];
    const a = [x, top],
      b = [x + d, top - d * 0.44],
      c = [x + d + w, top + (w - d) * 0.44],
      e = [x + w, top + w * 0.44];
    const down = ([a, b]) => [a, b + h];
    return (
      <g class="block" onClick={() => select(m.name)}>
        <title>
          {m.name} · {fmt(m.score)} / 100
        </title>
        {[
          [a, b, c, e],
          [a, e, down(e), down(a)],
          [e, c, down(c), down(e)],
        ].map((pts, k) => (
          <g>
            <polygon
              points={pts.join(" ")}
              fill={palette[k]}
              stroke="#fafbf5"
              stroke-width=".95"
            />
            <polygon
              points={pts.join(" ")}
              filter="url(#grain)"
              opacity=".15"
            />
          </g>
        ))}
      </g>
    );
  }
  function rowX(i) {
    return 354 - step * i;
  }
  function fmt(n) {
    return n.toFixed(1);
  }
  const cx = rowX(idx) + step * 0.5 + 24,
    cy = 198 + step * idx * 0.44 - current.score * 1.51 - step * 0.21 + 11;
  const labelY = Math.max(29, cy - 44);
  const labelX = Math.max(9, cx - 202);
  return (
    <figure>
      <svg
        viewBox="0 0 600 406"
        class="drawing"
        role="img"
        aria-label="Each column is a model. Height represents its score."
      >
        <defs>
          <filter id="grain" x="0" y="0" width="100%" height="100%">
            <feTurbulence
              baseFrequency=".58"
              numOctaves="3"
              stitchTiles="stitch"
              result="noise"
            />
            <feColorMatrix type="saturate" values="0" />
            <feComposite in2="SourceGraphic" operator="in" />
          </filter>
          <pattern
            id="dots"
            width="15"
            height="15"
            patternUnits="userSpaceOnUse"
          >
            <circle cx="2" cy="2" r=".85" fill="#bec9b8" />
          </pattern>
          <pattern
            id="hatch"
            width="5"
            height="5"
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(24)"
          >
            <path d="M0 0V5" stroke="#749480" stroke-width="1.3" />
          </pattern>
          <radialGradient id="fade">
            <stop offset=".45" stop-color="white" />
            <stop offset="1" stop-color="black" />
          </radialGradient>
          <mask id="wash">
            <rect width="600" height="406" fill="url(#fade)" />
          </mask>
        </defs>
        <rect width="600" height="406" fill="url(#dots)" mask="url(#wash)" />
        <path
          d="M35 338L536 118M22 284L293 403M85 401L579 184M286 137L576 265"
          fill="none"
          stroke="#7b9688"
          stroke-dasharray="4 5"
        />
        <path
          d="M91 317L390 185L568 263L268 395Z"
          fill="url(#hatch)"
          opacity=".65"
        />
        {rows.map(block)}
        <g pointer-events="none">
          <path
            d={`M${cx} ${cy} L${cx - 40} ${labelY} H${labelX}`}
            stroke="#b23155"
            stroke-width="1.2"
            fill="none"
          />
          <circle
            cx={cx}
            cy={cy}
            r="4"
            fill="#25221d"
            stroke="white"
            stroke-width="1.3"
          />
          <text x={labelX} y={labelY - 8} class="annotation">
            {current.short || current.name} · {fmt(current.score)}
          </text>
        </g>
      </svg>
      <figcaption>
        <button
          aria-label="Previous model"
          onClick={() =>
            select(rows[(idx + rows.length - 1) % rows.length].name)
          }
        >
          <ChevronLeft size={17} />
        </button>
        <span aria-live="polite">
          {current.name} · {fmt(current.score)}/100
        </span>
        <button
          aria-label="Next model"
          onClick={() => select(rows[(idx + 1) % rows.length].name)}
        >
          <ChevronRight size={17} />
        </button>
      </figcaption>
    </figure>
  );
}
