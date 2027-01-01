import { Attribution, Directory, Lab, labels } from "./labs";
import { ModelReport } from "./report";
import { Picker } from "./picker";
import "./app.css";
import "./studio.css";
import "./controls.css";
import { About } from "./about";
import { Gallery } from "./gallery";
import { Comparisons } from "./charts";
import { render } from "preact";
import { useEffect, useState } from "preact/hooks";
import { scaleLinear } from "d3-scale";
import { ArrowUpRight, ArrowDown, ArrowRight, ArrowLeft } from "lucide-preact";
import { Figure } from "./figure";
import data from "./public.json";

const short = [
  "Sabi-Noema",
  "GPT-6 Luna",
  "Inkling 2",
  "Qwen 3.8",
  "Qwen 4",
  "Muse",
  "Gemma 4",
  "Nemotron",
  "Blitz-1",
];
const suites = {
  coding: "Coding",
  logic: "Logic",
  math: "Math",
  agentic_tools: "Tools",
  vision: "Vision",
  long_context_factuality: "Context",
  writing_robustness: "Writing",
  webdev: "Web",
  gamedev: "Games",
  creative_image: "Image",
  creative_music: "Music",
};
const mean = (a) =>
  a.length ? (a.reduce((v, r) => v + r.score, 0) / a.length) * 100 : null;
const median = (a) => {
  const l = a.map((r) => r.tokens).sort((x, y) => x - y);
  return l.length
    ? (l[Math.floor(l.length / 2)] + l[Math.ceil(l.length / 2) - 1]) / 2
    : null;
};
const fmt = (x) => (x == null ? "—" : x.toFixed(1));
const count = (x) => (x == null ? "—" : x.toLocaleString("en-US"));
function publicRows(local, suite) {
  const group = data
    .map((m, i) => ({ ...m, short: short[i] }))
    .filter((m) => !local || (m.size && m.size < 50));
  const ids = group[0].data
    .filter((t) =>
      group.every((m) => m.data.some((r) => r.id === t.id && r.score != null)),
    )
    .map((t) => t.id);
  return group
    .map((m) => {
      const all = m.data.filter((t) => ids.includes(t.id)),
        subset = all.filter((t) => !suite || suite === t.suite);
      return {
        ...m,
        matched: subset,
        score: mean(subset),
        tokens: median(subset),
        n: subset.length,
        by: Object.fromEntries(
          Object.keys(suites).map((k) => [
            k,
            mean(all.filter((t) => t.suite === k)),
          ]),
        ),
      };
    })
    .sort((a, b) => b.score - a.score);
}
function Scatter({ rows, active, pick, select }) {
  const max = Math.max(...rows.map((r) => r.tokens));
  const x = scaleLinear()
    .domain([0, max * 1.08 || 1])
    .range([39, 544])
    .nice(5);
  const y = scaleLinear().domain([0, 100]).range([246, 14]);
  let high = -1;
  const frontier = [...rows]
    .sort((a, b) => a.tokens - b.tokens || b.score - a.score)
    .filter((m) => {
      if (m.score <= high) return false;
      high = m.score;
      return true;
    });
  const occupied = [];
  return (
    <svg
      viewBox="0 0 564 298"
      class="plot"
      aria-label="Score by median output tokens"
    >
      {y.ticks(5).map((t) => (
        <g>
          <line x1="39" x2="544" y1={y(t)} y2={y(t)} />
          <text x="28" y={y(t) + 4} text-anchor="end">
            {t}
          </text>
        </g>
      ))}
      {x.ticks(5).map((t) => (
        <g>
          <line x1={x(t)} x2={x(t)} y1="14" y2="246" stroke-dasharray="3 4" />
          <text x={x(t)} y="266" text-anchor="middle">
            {t >= 1000 ? +(t / 1000).toFixed(1) + "k" : t}
          </text>
        </g>
      ))}
      <text x="293" y="294" text-anchor="middle">
        Median output tokens per task
      </text>
      <polyline
        fill="none"
        stroke="#b43455"
        stroke-width="1.7"
        stroke-dasharray="5 4"
        points={frontier.map((m) => x(m.tokens) + "," + y(m.score)).join(" ")}
      />
      {rows.map((m) => {
        const a = x(m.tokens),
          b = y(m.score),
          width = m.short.length * 7 + 4;
        const options = [
          [-width / 2, -15],
          [-width / 2, 24],
          [12, 4],
          [-width - 12, 4],
          [-width / 2, -31],
          [-width / 2, 40],
        ];
        const pos = options
          .map(([dx, dy]) => [a + dx, b + dy])
          .find(
            ([u, v]) =>
              u > 34 &&
              u + width < 557 &&
              v >= 11 &&
              v < 246 &&
              !occupied.some(
                ([l, t, w]) =>
                  u < l + w + 4 && u + width + 4 > l && Math.abs(v - t) < 17,
              ) &&
              !rows.some(
                (r) =>
                  x(r.tokens) > u - 8 &&
                  x(r.tokens) < u + width + 8 &&
                  y(r.score) > v - 17 &&
                  y(r.score) < v + 9,
              ),
          );
        if (pos) occupied.push([...pos, width]);
        return (
          <g
            onClick={() => select(m.name)}
            onMouseEnter={() => pick(m.name)}
            onMouseLeave={() => pick("")}
            class="dot"
            role="button"
            tabindex="0"
            aria-label={m.name + " " + fmt(m.score) + " points"}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                select(m.name);
              }
            }}
          >
            <title>
              {m.name} · {fmt(m.score)} / 100 · {count(m.tokens)} tokens
            </title>
            <circle
              cx={a}
              cy={b}
              r={active === m.name ? 13 : 10}
              fill={m.c}
              opacity=".14"
            />
            <circle
              cx={a}
              cy={b}
              r="6.4"
              fill={m.c}
              stroke="white"
              stroke-width="1.6"
            />
            {pos && (
              <text
                class="point"
                x={pos[0] + width / 2}
                y={pos[1]}
                text-anchor="middle"
              >
                {m.short}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}
function Chart({ rows, pick }) {
  return (
    <section class="card">
      <h2>Benchmark score</h2>
      <p>Select a model to view its profile</p>
      <div class="bars">
        {rows.map((m, i) => (
          <a
            class="bar"
            href={href(m)}
            data-highlight={m.c === "#b12d50"}
            onMouseEnter={() => pick(m.name)}
            onMouseLeave={() => pick("")}
          >
            <b>{rank(rows, m)}</b>
            <strong>{m.name} ↗</strong>
            <div class="track">
              <div style={{ width: m.score + "%", background: m.c }} />
            </div>
            <em>{fmt(m.score)}</em>
          </a>
        ))}
      </div>
    </section>
  );
}
const href = (m) => "#model/" + m.slug;
const rank = (rows, m) =>
  1 +
  rows.filter((x) => fmt(x.score) !== fmt(m.score) && x.score > m.score).length;
const all = publicRows(false, "");
const icon = <ArrowUpRight size={15} />;
const berry = "#b12d50",
  ink = "#1d4536";
function Board() {
  const [local, limit] = useState(false),
    [suite, choose] = useState(""),
    [active, pick] = useState(""),
    [selected, select] = useState("Sabi-Noema-1.5");
  const input = publicRows(local, suite);
  const current =
    input.find((m) => m.name === (active || selected)) || input[0];
  const focus = current.name;
  const rows = input.map((m) => ({ ...m, c: m.name === focus ? berry : ink }));
  return (
    <>
      <div class="intro">
        <div>
          <h1>
            Local AI
            <br />
            leaderboard
          </h1>
          <p>
            Compare eight models from seven research labs. This preview uses the
            public Frontier v2 pilot for all rankings. No private results have
            been released.
          </p>
          <div class="actions">
            <a class="primary" href={href(current)}>
              View model profile <ArrowRight size={17} />
            </a>
            <a href="#labs">Explore labs {icon}</a>
          </div>
        </div>
        <Figure {...{ rows, focus, select }} />
      </div>
      <div id="results">
        <div class="series">
          Frontier v2 <span>/</span> {rows.length} models <span>/</span>{" "}
          {rows[0].n} shared tasks
        </div>
        <div class="filters">
          <div class="switch">
            {[false, true].map((v) => (
              <button
                class={v === local ? "on" : ""}
                aria-pressed={v === local}
                onClick={() => {
                  limit(v);
                  if (!publicRows(v, suite)[0].n) choose("");
                }}
              >
                {v ? "Under 50B" : "All models"}
              </button>
            ))}
          </div>
          <Picker
            aria-label="Ranking and scatter suite"
            value={suite}
            onChange={(e) => choose(e.target.value)}
          >
            <option value="">All suites</option>
            {Object.entries(suites).map(([k, v]) => (
              <option value={k} disabled={rows[0].by[k] == null}>
                {v}
                {rows[0].by[k] == null ? " · no shared scores" : ""}
              </option>
            ))}
          </Picker>
        </div>
      </div>
      <div class="pair">
        <Chart rows={rows} pick={pick} />
        <section class="card">
          <h2>Quality vs. output length</h2>
          <p>Higher scores rise. Shorter responses sit to the left.</p>
          <Scatter {...{ rows, active, pick, select }} />
          <a class="readout" href={href(current)}>
            {current.name} · {fmt(current.score)} points ·{" "}
            {count(current.tokens)} tokens ↗
          </a>
        </section>
      </div>
      <Comparisons
        key={String(local)}
        rows={publicRows(local, "")}
        focus={focus}
        select={select}
      />
    </>
  );
}
function Metrics({ stats }) {
  return (
    <div class="stats">
      {stats.map(([name, val, caption]) => (
        <div>
          <small>{name}</small>
          <strong>{val}</strong>
          <p>{caption}</p>
        </div>
      ))}
    </div>
  );
}
function Signature({ m }) {
  const [hover, set] = useState(null);
  const tasks = Object.keys(suites).flatMap((k) =>
    m.data.filter((t) => t.suite === k),
  );
  return (
    <div class="signature">
      <svg
        viewBox="0 0 340 330"
        role="img"
        aria-label="Each spoke shows one public task score"
      >
        {tasks.map((t, i) => (
          <g
            transform={"rotate(" + (360 * i) / tasks.length + " 170 165)"}
            onClick={() => set(t)}
            role="button"
            tabindex="0"
            aria-label={t.title}
            onFocus={() => set(t)}
            onBlur={() => set(null)}
            onKeyDown={(e) => {
              if (e.key === "Enter") set(t);
            }}
            onMouseEnter={() => set(t)}
            onMouseLeave={() => set(null)}
          >
            <rect
              x="166.3"
              y="12"
              width="7.4"
              height="66"
              rx="2"
              fill="#e1e8db"
            />
            <rect
              x="166.3"
              y={78 - (t.score == null ? 8 : 5 + t.score * 61)}
              width="7.4"
              height={t.score == null ? 8 : 5 + t.score * 61}
              rx="2"
              fill={
                hover === t
                  ? "#c3570e"
                  : t.score == null
                    ? "#9d9f98"
                    : t.score === 0
                      ? "#ad5028"
                      : t.score >= 0.8
                        ? berry
                        : ink
              }
            >
              <title>{t.title}</title>
            </rect>
          </g>
        ))}
        <text x="170" y="168" text-anchor="middle" class="big">
          {fmt(
            hover ? (hover.score == null ? null : hover.score * 100) : m.score,
          )}
        </text>
        <text x="170" y="193" text-anchor="middle">
          {hover ? suites[hover.suite] : "Shared score"}
        </text>
      </svg>
      <small>
        {hover ? hover.title : "One spoke per task · 68 public tasks"}
      </small>
    </div>
  );
}
function Distribution({ m, peer }) {
  const [stat, metric] = useState(2);
  const samples = [m, peer].map((r) =>
    r.matched.map((t) => t.tokens).sort((a, b) => a - b),
  );
  const top = Math.max(...samples.flat());
  const marks = [0, 0.25, 0.5, 0.75, 0.95, 1];
  const values = samples.map((a) =>
    marks.map((q) => {
      const idx = q * (a.length - 1),
        lo = Math.floor(idx);
      return Math.round(a[lo] + (a[Math.ceil(idx)] - a[lo]) * (idx - lo));
    }),
  );
  return (
    <section class="comparison distribution">
      <h2>Output length distribution</h2>
      <p>
        Reported completion tokens on the same 63 tasks. The box contains the
        middle half of responses. The line inside marks the median.
      </p>
      <Picker
        aria-label="Output percentile"
        value={stat}
        onChange={(e) => metric(+e.target.value)}
      >
        {["Shortest", "P25", "Median", "P75", "P95", "Longest"].map((s, i) => (
          <option value={i}>{s}</option>
        ))}
      </Picker>
      <div class="ranges">
        {values.map(([min, q1, med, q3, p95, max], i) => (
          <button
            class="range"
            title="Cycle percentile"
            onClick={() => metric((stat + 1) % 6)}
          >
            <strong>{[m, peer][i].name}</strong>
            <div class="rail" style={{ color: i ? ink : berry }}>
              <div
                class="extent"
                style={{
                  left: (min / top) * 100 + "%",
                  width: ((max - min) / top) * 100 + "%",
                }}
              />
              <div
                class="box"
                style={{
                  left: (q1 / top) * 100 + "%",
                  width: ((q3 - q1) / top) * 100 + "%",
                }}
              />
              <div class="mid" style={{ left: (med / top) * 100 + "%" }} />
              <u
                class="marker"
                style={{ left: (values[i][stat] / top) * 100 + "%" }}
              />
            </div>
            <small>{count(values[i][stat])} tokens</small>
          </button>
        ))}
      </div>
    </section>
  );
}
function Profile({ m, area, against }) {
  const initialArea = Object.hasOwn(suites, area) ? area : "";
  useEffect(() => {
    if (initialArea) document.querySelector(".comparison")?.scrollIntoView();
  }, [initialArea]);
  const [domain, setDomain] = useState(initialArea),
    [result, setResult] = useState(-1);
  const [compare, set] = useState(
    all.find((r) => r.slug === against && r.slug !== m.slug)?.slug ||
      all.find((r) => r.slug !== m.slug).slug,
  );
  const peer = all.find((r) => r.slug === compare);
  const base = m.matched;
  const diffs = base.map(
    (t) => t.score - peer.matched.find((r) => r.id === t.id).score,
  );
  const relevant = diffs.filter((_, i) => !domain || base[i].suite === domain);
  const wins = relevant.filter((x) => x > 0).length,
    losses = relevant.filter((x) => x < 0).length,
    draws = relevant.length - wins - losses;
  const grades = m.data.filter((t) => t.score != null);
  const spec = m.size
    ? m.size.toFixed(2) + "B total parameters"
    : "Parameter count unavailable";
  return (
    <>
      <div class="crumb">
        <a href="#leaderboard">
          <ArrowLeft size={16} /> Leaderboard
        </a>
        <Picker
          aria-label="Change model"
          value={m.slug}
          onChange={(e) => (location.hash = "model/" + e.target.value)}
        >
          {all.map((x) => (
            <option value={x.slug}>{x.name}</option>
          ))}
        </Picker>
      </div>
      <div class="profile">
        <div>
          <h1>{m.name}</h1>
          <p>
            {spec} · {count(m.context)} configured context tokens
          </p>
          <code>{m.checkpoint}</code>
          <Attribution m={m} />
          <div class="actions">
            <button
              class="primary"
              onClick={() =>
                document.querySelector(".comparison").scrollIntoView()
              }
            >
              Compare models <ArrowDown size={16} />
            </button>
            <button
              onClick={() => document.getElementById("report").scrollIntoView()}
            >
              Model report <ArrowDown size={16} />
            </button>
          </div>
        </div>
        <Signature m={m} />
      </div>
      <Metrics
        stats={[
          [
            "Shared score",
            fmt(m.score) + "/100",
            "Rank " + rank(all, m) + " of 8 · 63 matched tasks",
          ],
          ["Median output", count(m.tokens), "Tokens per matched task"],
          [
            "Full credit",
            grades.filter((t) => t.score === 1).length + " / " + grades.length,
            "Across all graded tasks",
          ],
          [
            "Truncations",
            m.data.filter((t) => t.cut).length + " / 68",
            m.data.filter((t) => t.error).length + " execution errors",
          ],
        ]}
      />
      <ModelReport m={m} />
      <section class="comparison">
        <div class="between">
          <h2>Head to head</h2>
          <Picker
            aria-label="Compare against"
            value={compare}
            onChange={(e) => set(e.target.value)}
          >
            {all
              .filter((r) => r.slug !== m.slug)
              .map((r) => (
                <option value={r.slug}>vs. {r.name}</option>
              ))}
          </Picker>
        </div>
        <div class="legend">
          <strong>
            <u />
            {m.name}
          </strong>
          <a href={href(peer)}>
            <u />
            {peer.name} {icon}
          </a>
        </div>
        <div class="split">
          <div>
            {Object.entries(suites).map(([k, name]) => (
              <button
                class="lane"
                onClick={() => setDomain(domain === k ? "" : k)}
                aria-pressed={domain === k}
              >
                <span>{name}</span>
                <div>
                  {[m, peer].map((r) => (
                    <i style={{ width: (r.by[k] ?? 0) + "%" }} />
                  ))}
                </div>
                <b>{fmt(m.by[k])}</b>
                <b>{fmt(peer.by[k])}</b>
              </button>
            ))}
          </div>
          <aside>
            <h3>
              {domain ? suites[domain] : "All shared tasks"} ·{" "}
              {base.filter((t) => !domain || t.suite === domain).length} tasks
            </h3>
            <div class="outcomes">
              {[
                [wins, "Wins"],
                [draws, "Ties"],
                [losses, "Losses"],
              ].map(([n, l], i) => (
                <button
                  aria-pressed={result === i}
                  onClick={() => setResult(result === i ? -1 : i)}
                >
                  <strong>{n}</strong>
                  {l}
                </button>
              ))}
            </div>
            <div class="stack">
              {[wins, draws, losses].map((x, i) => (
                <i
                  onClick={() => setResult(i)}
                  style={{
                    opacity: result < 0 || result === i ? 1 : 0.35,
                    width: (x / (relevant.length || 1)) * 100 + "%",
                  }}
                />
              ))}
            </div>
            {result >= 0 && (
              <div class="tasklist">
                {base
                  .filter(
                    (t, i) =>
                      (!domain || t.suite === domain) &&
                      Math.sign(diffs[i]) === 1 - result,
                  )
                  .map((t) => (
                    <div>{t.title}</div>
                  ))}
                {![wins, draws, losses][result] && "No matching tasks"}
              </div>
            )}
            <p>
              Overall, {m.name}{" "}
              {m.score >= peer.score ? "leads by" : "trails by"}{" "}
              {fmt(Math.abs(m.score - peer.score))} points on average. Median
              output was {count(m.tokens)} tokens versus {count(peer.tokens)}.
            </p>
            <p>
              Both models use the same eight-model task intersection. A dash
              marks a suite with no common grades.
            </p>
            <a href="#about/scoring">How scoring works {icon}</a>
          </aside>
        </div>
      </section>
      <Distribution m={m} peer={peer} />
    </>
  );
}
function Guide() {
  return (
    <div class="method">
      {[
        [
          "Private leaderboard protocol (planned)",
          "Every model receives the same private tasks. We average trials within each task, then tasks within each suite, giving each suite equal weight. A release requires all grades. We publish one score per model on a 100-point scale. Until that release, the leaderboard uses the same public pilot as the output gallery.",
        ],
        [
          "Public pilot",
          "Frontier v2 contains 68 tasks and eight models. The pilot leaderboard averages scores on tasks graded for every selected model. This leaves 63 tasks for all eight models or 64 for the six models with known parameter counts below 50B. Larger models and unknown sizes are excluded by that filter. The gallery presents the same outputs without grades.",
        ],
        [
          "Model profiles",
          "Shared scores, median output and head-to-head results use the fixed 63-task intersection across all eight models, regardless of filters on the leaderboard. A win means a higher unrounded score on the same task. Full credit, errors and truncations cover the complete run. The radial chart shows all 68 tasks. Longer spokes mean higher scores. Rust marks zero credit and gray marks a missing grade.",
        ],
        [
          "Token efficiency",
          "Each dot pairs a model’s score with its median reported completion length. The dashed line connects models for which no alternative has both a score at least as high and output at least as short, with one strict improvement. Tokenizers differ. Output length alone cannot establish speed, price, memory use or energy consumption.",
        ],
        [
          "Limits of comparison",
          "Parameter counts and context windows are profile metadata. The configured context limit is not a measured recall result. A single run cannot establish that a small difference is significant. Compare only within the same release.",
        ],
      ].map(([title, copy], i) => (
        <div class="methodrow">
          <small>0{i + 1}</small>
          <h2>{title}</h2>
          <p>{copy}</p>
        </div>
      ))}
    </div>
  );
}
function App() {
  const [route, go] = useState(location.hash);
  useEffect(() => {
    const update = () => {
      go(location.hash);
      window.scrollTo({ top: 0, behavior: "instant" });
    };
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  const [page, id, area, against] = route.slice(1).split("/");
  const labPage = [
    "labs",
    "lab",
    "developer",
    "developers",
    "providers",
    "provider",
  ].includes(page);
  const tab =
    !page || page === "about" || page === "methodology"
      ? "about"
      : ["gallery", "public"].includes(page)
        ? "gallery"
        : "leaderboard";
  useEffect(() => {
    if (route === "#about/scoring") {
      const d = document.getElementById("scoring");
      if (d) {
        d.open = true;
        d.scrollIntoView();
      }
    }
  }, [route]);
  const item = page === "model" ? all.find((m) => m.slug === id) : null;
  useEffect(() => {
    document.title =
      (item?.name ||
        (labPage
          ? labels[id] || "Research labs"
          : {
              leaderboard: "Leaderboard",
              gallery: "Output gallery",
              about: "About",
            }[tab])) + " · TensorBench";
  }, [route]);
  return (
    <>
      <header>
        <nav>
          <a class="brand" href="#about">
            <svg viewBox="0 0 40 40" width="38">
              <path
                fill="currentColor"
                d="M0 22l10-5v21L0 33zm13-9 10-5v30H13z"
              />
              <path fill={berry} d="M26 5 36 0v33l-10 5z" />
            </svg>
            TensorBench
          </a>
          <div class="tabs">
            {[
              ["about", "About"],
              ["leaderboard", "Leaderboard"],
              ["gallery", "Output gallery"],
            ].map(([k, v]) => (
              <a href={"#" + k} aria-current={tab === k ? "page" : undefined}>
                {v}
              </a>
            ))}
          </div>
          <a
            class="github"
            href="https://github.com/shanmukh05/TensorBench"
            target="_blank"
            rel="noreferrer"
          >
            GitHub {icon}
          </a>
        </nav>
      </header>
      <main>
        {tab === "about" ? (
          <About guide={<Guide />} />
        ) : tab === "gallery" ? (
          <Gallery rows={data} suites={suites} key={route} initial={id} />
        ) : (
          <>
            <div class="boardNav">
              {[
                ["leaderboard", "Model rankings"],
                ["labs", "Research labs"],
              ].map(([k, name]) => (
                <a
                  href={"#" + k}
                  aria-current={(k === "labs") === labPage ? "page" : undefined}
                >
                  {name}
                </a>
              ))}
            </div>
            {item ? (
              <Profile m={item} key={route} area={area} against={against} />
            ) : labPage ? (
              id ? (
                <Lab rows={all} key={route} id={id} suites={suites} />
              ) : (
                <Directory rows={all} />
              )
            ) : (
              <Board />
            )}
          </>
        )}
        <footer>
          TensorBench · Frontier v2 pilot{" "}
          <a href="#about/scoring">Scoring guide {icon}</a>
        </footer>
      </main>
    </>
  );
}
render(<App />, document.querySelector("#app"));
