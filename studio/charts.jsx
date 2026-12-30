import { Picker } from "./picker";
import { useState } from "preact/hooks";
import pairs from "./pairs.json";
import { line, curveMonotoneX } from "d3-shape";
const fmt = (x) => (x == null ? "—" : x.toFixed(1));
const avg = (a) =>
  a.length ? (100 * a.reduce((x, y) => x + y.score, 0)) / a.length : null;
const color = [
  "#15593e",
  "#bd335b",
  "#95551c",
  "#58396b",
  "#728d20",
  "#ce5e2f",
  "#504035",
  "#89705b",
];
const names = ["Reasoning", "Creative code", "Coding", "Tool use"];
const groups = [
  ["logic", "math", "vision", "long_context_factuality"],
  ["creative_image", "creative_music", "webdev", "gamedev"],
  ["coding"],
  ["agentic_tools"],
];
export function Comparisons({ rows, focus, select }) {
  const [a, setA] = useState(0),
    [b, setB] = useState(1),
    [budget, setBudget] = useState(16000),
    [pair, setPair] = useState(""),
    [out, highlight] = useState(null);
  const ids = Object.entries(pairs).filter((p) =>
    p.every((id) => rows[0].matched.some((t) => t.id === id)),
  );
  const usable = ids.filter(([k]) => !pair || pair === k);
  const active = rows.find((r) => r.name === focus) || rows[0];
  const family = (r, i) =>
    avg(r.matched.filter((t) => groups[i].includes(t.suite)));
  const pct = (r, v) =>
    (100 * r.matched.filter((t) => t.score === 1 && t.tokens <= v).length) /
    r.matched.length;
  const limits = [
    0, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 256000,
  ];
  const x = (v) => 40 + Math.max(0, Math.log2(v / 1000) + 1) * 53;
  const y = (v) => 211 - v * 1.87;
  const lineFor = (r) =>
    line()
      .curve(curveMonotoneX)
      .x(x)
      .y((v) => y(pct(r, v)))(limits);
  const tests = (r) => [
    r.data.filter((t) => t.score === 1).length,
    r.data.filter((t) => t.score > 0 && t.score < 1).length,
    r.data.filter((t) => t.score === 0).length,
    r.data.filter((t) => t.score == null).length,
  ];
  const labels = ["Full credit", "Partial", "Zero", "Unscored"];
  const dropdown = (v, update, other, title) => (
    <Picker
      aria-label={title}
      value={v}
      onChange={(e) => update(+e.target.value)}
    >
      {names.map((n, i) => (
        <option disabled={i === other} value={i}>
          {n}
        </option>
      ))}
    </Picker>
  );
  return (
    <section class="comparisons">
      <div class="between">
        <div>
          <h2>Where models differ</h2>
          <p>
            These comparisons span the full pilot for the selected models. The
            suite filter above applies to the ranking and scatter plot.
          </p>
        </div>
        <a href={"#model/" + active.slug}>{active.name} ↗</a>
      </div>
      <div class="plotgrid">
        <section>
          <h3>Capability gaps</h3>
          <p>Mean score on shared tasks in each area. Pick two to compare.</p>
          <div class="legend">
            {dropdown(a, setA, b, "First area")}
            {dropdown(b, setB, a, "Second area")}
          </div>
          {rows.map((m) => {
            const l = family(m, a),
              r = family(m, b);
            return (
              <button
                class={"gapline " + (m === active ? "isactive" : "")}
                onClick={() => select(m.name)}
              >
                <span>{m.short}</span>
                <b>{fmt(l)}</b>
                <div>
                  <i
                    style={{
                      left: Math.min(l, r) + "%",
                      width: Math.abs(l - r) + "%",
                    }}
                  />
                  <u style={{ left: l + "%" }} />
                  <u style={{ left: r + "%" }} />
                </div>
                <b>{fmt(r)}</b>
              </button>
            );
          })}
        </section>
        <section>
          <h3>Performance under a token limit</h3>
          <p>
            Fraction of matched tasks with full credit at or below the token
            limit. Drag to filter recorded outputs.
          </p>
          <svg viewBox="0 0 540 245" class="curve">
            {[0, 25, 50, 75, 100].map((t) => (
              <g>
                <line x1="40" x2="517" y1={y(t)} y2={y(t)} />
                <text x="0" y={y(t) + 4}>
                  {t}%
                </text>
              </g>
            ))}
            {limits.slice(1).map((t) => (
              <text x={x(t)} y="233" text-anchor="middle">
                {t / 1000}k
              </text>
            ))}
            {rows.map((r, i) => (
              <path
                d={lineFor(r)}
                fill="none"
                stroke={color[i]}
                strokeWidth={r === active ? 4 : 2}
                opacity={r === active ? 1 : 0.47}
                onClick={() => select(r.name)}
              >
                <title>{r.name}</title>
              </path>
            ))}
            <path
              d={"M" + x(budget) + " 15V211"}
              stroke="#49443c"
              stroke-dasharray="4 3"
            />
            <circle
              r="6"
              fill={color[rows.indexOf(active)]}
              cx={x(budget)}
              cy={y(pct(active, budget))}
            />
          </svg>
          <input
            aria-label="Token limit"
            type="range"
            min="1"
            max="9"
            value={limits.indexOf(budget)}
            onInput={(e) => setBudget(limits[e.target.value])}
          />
          <div class="between">
            <Picker
              aria-label="Curve model"
              value={focus}
              onChange={(e) => select(e.target.value)}
            >
              {rows.map((m) => (
                <option value={m.name}>{m.short}</option>
              ))}
            </Picker>
            <strong>
              {fmt(pct(active, budget))}% at {budget / 1000}k
            </strong>
          </div>
        </section>
        <section>
          <h3>Harder variants</h3>
          <p>
            Average scores on matched original and challenge tasks. Only pairs
            scored for the full selection count.
          </p>
          <Picker
            aria-label="Challenge pair"
            value={pair}
            onChange={(e) => setPair(e.target.value)}
          >
            <option value="">All {ids.length} shared pairs</option>
            {ids.map(([id]) => (
              <option value={id}>
                {active.data.find((t) => t.id === id).title}
              </option>
            ))}
          </Picker>
          {rows.map((m) => {
            const [base, hard] = [1, 0].map((i) =>
              avg(usable.map((p) => m.data.find((t) => t.id === p[i]))),
            );
            return (
              <button
                class={"gapline " + (active === m ? "isactive" : "")}
                onClick={() => select(m.name)}
              >
                <span>{m.short}</span>
                <b>{fmt(base)}</b>
                <svg viewBox="0 0 150 34" preserveAspectRatio="none">
                  <path
                    stroke={base > hard ? "#ba3357" : "#15593e"}
                    strokeWidth="2.5"
                    d={
                      "M4 " + (29 - base * 0.24) + "L146 " + (29 - hard * 0.24)
                    }
                  />
                  <circle cx="4" cy={29 - base * 0.24} r="3" />
                  <circle cx="146" cy={29 - hard * 0.24} r="3" />
                </svg>
                <b>{fmt(hard)}</b>
              </button>
            );
          })}
          <small>Original → Challenge · {usable.length} pairs</small>
        </section>
        <section>
          <h3>Outcome mix</h3>
          <p>
            All 68 tasks, including missing grades. Select a segment to see its
            count.
          </p>
          <div class="mixlegend">
            {labels.map((l, i) => (
              <button onClick={() => highlight(i)}>
                <u style={{ background: color[i] }} />
                {l}
              </button>
            ))}
          </div>
          {rows.map((m) => (
            <div class="mix">
              <button
                class={m === active ? "isactive" : ""}
                onClick={() => select(m.name)}
              >
                {m.short}
              </button>
              <div>
                {tests(m).map((n, i) =>
                  n > 0 ? (
                    <button
                      aria-label={m.name + " " + labels[i] + " " + n}
                      title={labels[i] + " · " + n}
                      style={{
                        width: (n / 68) * 100 + "%",
                        background: color[i],
                        opacity: out == null || i === out ? 1 : 0.3,
                      }}
                      onClick={() => {
                        select(m.name);
                        highlight(i);
                      }}
                    />
                  ) : null,
                )}
              </div>
            </div>
          ))}
          <button class="readout" onClick={() => highlight(null)}>
            {active.short} · {labels[out ?? 0]} · {tests(active)[out ?? 0]} / 68{" "}
            {out != null ? " ×" : ""}
          </button>
        </section>
      </div>
    </section>
  );
}
