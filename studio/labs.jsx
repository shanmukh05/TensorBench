import { useState } from "preact/hooks";
import { ArrowLeft, ArrowUpRight, ChevronRight, Search } from "lucide-preact";
import { Picker } from "./picker";
import watchlist from "./watchlist.json";
const aliases = {
  "meta-llama": "meta",
  "meta-models": "meta",
  sabicap: "sabi",
  thinkingmachines: "thinking-machines",
};
export const labels = {
  sabi: "Sabi",
  openai: "OpenAI",
  nipux: "NIPUX",
  "thinking-machines": "Thinking Machines",
  qwen: "Qwen",
  meta: "Meta",
  google: "Google",
  nvidia: "NVIDIA",
  microsoft: "Microsoft",
  liquidai: "Liquid AI",
  "deepseek-ai": "DeepSeek",
  mistralai: "Mistral AI",
  coherelabs: "Cohere",
  allenai: "Allen Institute for AI",
  openbmb: "OpenBMB",
  "ibm-granite": "IBM",
  "zai-org": "Z.ai",
  huggingfacetb: "Hugging Face",
  "lgai-exaone": "LG AI Research",
  xiaomimimo: "Xiaomi",
  apple: "Apple",
  nanbeige: "Nanbeige",
  "arcee-ai": "Arcee AI",
  moonshotai: "Moonshot AI",
  inclusionai: "InclusionAI",
  baidu: "Baidu",
  "bytedance-seed": "ByteDance Seed",
};
const evaluated = {
  "SabiNoema1.5": "sabicap/sabi-noema-1.5",
  Inkling2Mini: "thinkingmachines/Inkling-2-Mini",
  Qwen38_27B: "Qwen/Qwen3.8-27B",
  Qwen4_35B: "Qwen/Qwen4-35B-A3B",
  MuseGlimmer30B: "meta-models/Muse-Glimmer-30B",
  Gemma4_31B: "google/gemma-4-31B-it",
  Nemotron3Nano30B: "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
};
const labFor = (id) => {
  const owner = id.split("/")[0].toLowerCase();
  return aliases[owner] || owner;
};
const owner = (m) =>
  m.slug === "GPT6Luna" ? "openai" : labFor(evaluated[m.slug] || m.checkpoint);
const link = (id) => "#lab/" + id;
const model = (m) => "#model/" + m.slug;
export function Attribution({ m }) {
  const lab = owner(m);
  return (
    <div class="attribution">
      <a href={link(lab)}>
        Research lab <strong>{labels[lab]}</strong> ↗
      </a>
    </div>
  );
}
const fmt = (n) => (n == null ? "—" : n.toFixed(1));
const count = (n) => n.toLocaleString("en-US");
const metrics = {
  score: ["Shared score", (m) => m.score, fmt],
  tokens: ["Median output tokens", (m) => m.tokens, count],
  full: [
    "Full-credit tasks",
    (m) => m.matched.filter((t) => t.score === 1).length,
    (n) => n + " / 63",
  ],
  cut: [
    "Truncated responses",
    (m) => m.data.filter((t) => t.cut).length,
    (n) => n + " / 68",
  ],
  errors: [
    "Execution errors",
    (m) => m.data.filter((t) => t.error).length,
    (n) => n + " / 68",
  ],
};

const labs = [...new Set(watchlist.map((w) => labFor(w.id)))];
for (const id of labs) labels[id] ??= id;
const catalog = (id) =>
  watchlist
    .filter((w) => labFor(w.id) === id)
    .sort((a, b) => (b.created || "").localeCompare(a.created || ""));
const month = (day) =>
  day
    ? new Date(day).toLocaleDateString("en-US", {
        month: "short",
        year: "numeric",
        timeZone: "UTC",
      })
    : "Unknown";
function quarters(entries) {
  const map = new Map();
  for (const w of entries)
    if (w.created) {
      const key =
        w.created.slice(0, 4) +
        " Q" +
        Math.ceil(Number(w.created.slice(5, 7)) / 3);
      map.set(key, [...(map.get(key) || []), w]);
    }
  const labels = [...map.keys()].reverse();
  if (!labels.length) return [];
  const index = (k) => Number(k.slice(0, 4)) * 4 + Number(k.slice(-1)) - 1;
  const start = index(labels[0]);
  return Array.from({ length: index(labels.at(-1)) - start + 1 }, (_, i) => {
    const k = Math.floor((start + i) / 4) + " Q" + (((start + i) % 4) + 1);
    return [k, map.get(k) || []];
  });
}
export function Directory({ rows }) {
  const [q, search] = useState(""),
    [mode, setMode] = useState("All labs");
  const sets = labs
    .map((id) => ({
      id,
      entries: catalog(id),
      members: rows.filter((m) => owner(m) === id),
    }))
    .filter(
      ({ id, entries, members }) =>
        (mode === "All labs" || (mode === "Evaluated") === !!members.length) &&
        [labels[id], ...entries.map((e) => e.id), ...members.map((m) => m.name)]
          .join(" ")
          .toLowerCase()
          .includes(q.trim().toLowerCase()),
    )
    .sort(
      (a, b) =>
        b.members.length - a.members.length ||
        b.entries.length - a.entries.length ||
        (labels[a.id] || a.id).localeCompare(labels[b.id] || b.id),
    );
  return (
    <section class="directory">
      <h1>Research labs</h1>
      <p>
        Track model families across {labs.length} labs. The watchlist includes{" "}
        {watchlist.length} public checkpoints. Only the eight evaluated models
        contribute to the pilot rankings.
      </p>
      <div class="labTools">
        <label>
          <Search size={16} />
          <input
            type="search"
            aria-label="Search labs or models"
            placeholder="Search labs or models"
            value={q}
            onInput={(e) => search(e.target.value)}
          />
        </label>
        <div class="switch">
          {["All labs", "Evaluated", "Watchlist only"].map((x) => (
            <button
              class={mode === x ? "on" : ""}
              aria-pressed={mode === x}
              onClick={() => setMode(x)}
            >
              {x}
            </button>
          ))}
        </div>
      </div>
      <div class="providerGrid">
        {sets.map(({ id, entries, members }) => (
          <a href={link(id)} class="providerCard">
            <div class="between">
              <h2>{labels[id]}</h2>
              <ArrowUpRight size={20} />
            </div>
            <p>
              {entries.length} on watchlist · {members.length} evaluated
            </p>
            <div class="lastEntry">
              <small>Latest Hub entry · {month(entries[0].created)}</small>
              <strong>{entries[0].id.split("/")[1]}</strong>
            </div>
            <div class="between lead">
              {members.length ? (
                <>
                  <strong>{members[0].name}</strong>
                  <b>{fmt(members[0].score)}</b>
                </>
              ) : (
                <small>Awaiting evaluation</small>
              )}
            </div>
          </a>
        ))}
      </div>
      {!sets.length && (
        <p>No matching labs. Try a different search or filter.</p>
      )}
      <p>
        Cards show each lab’s highest scoring pilot model when available. Dates
        reflect repository creation on Hugging Face and may precede the public
        launch.
      </p>
    </section>
  );
}
function Timeline({ entries, members }) {
  const [period, filter] = useState(""),
    [sort, order] = useState("Newest first"),
    [q, search] = useState("");
  const columns = quarters(entries),
    max = Math.max(1, ...columns.map(([, list]) => list.length));
  const results = Object.fromEntries(
    members.map((m) => [evaluated[m.slug], m]),
  );
  const filtered = (
    period ? columns.find(([k]) => k === period)[1] : entries
  ).filter((w) => w.id.toLowerCase().includes(q.toLowerCase()));
  if (sort === "Smallest first") filtered.sort((a, b) => a.size - b.size);
  if (sort === "Oldest first") filtered.reverse();
  return (
    <section class="providerPanel">
      <div class="between">
        <h2>Checkpoint timeline</h2>
        <button
          class="export"
          onClick={() => {
            filter("");
            search("");
          }}
        >
          All dates · {entries.length}
        </button>
      </div>
      <p>
        Tracked repositories by creation quarter on Hugging Face. These dates
        can precede launch. Select a quarter to filter the list.
      </p>
      <div class="quarterChart">
        {columns.map(([k, list]) => (
          <button
            disabled={!list.length}
            aria-pressed={period === k}
            onClick={() => filter(period === k ? "" : k)}
          >
            <b>{list.length}</b>
            <i style={{ height: (82 * list.length) / max + "px" }} />
            <small>{k}</small>
          </button>
        ))}
      </div>
      <div class="labTools">
        <label>
          <Search size={16} />
          <input
            type="search"
            aria-label="Filter checkpoints"
            value={q}
            onInput={(e) => search(e.target.value)}
            placeholder="Filter checkpoints"
          />
        </label>
        <Picker
          aria-label="Order checkpoints"
          value={sort}
          onChange={(e) => order(e.target.value)}
        >
          {["Newest first", "Oldest first", "Smallest first"].map((s) => (
            <option value={s}>{s}</option>
          ))}
        </Picker>
      </div>
      <div class="history">
        {filtered.map((w) => (
          <div>
            <time>{w.created || "Undated"}</time>
            <a
              href={"https://huggingface.co/" + w.id}
              target="_blank"
              rel="noreferrer"
            >
              {w.id.split("/")[1]} ↗
            </a>
            <small>≈ {w.size.toFixed(2)}B</small>
            {results[w.id] ? (
              <a href={model(results[w.id])}>
                Score {fmt(results[w.id].score)} ↗
              </a>
            ) : (
              <small>Watchlist</small>
            )}
          </div>
        ))}
        {!filtered.length && <p>No matching checkpoints in this period.</p>}
      </div>
    </section>
  );
}
export function Lab({ id, rows, suites }) {
  if (!labs.includes(id)) return <Directory rows={rows} />;
  const members = rows.filter((m) => owner(m) === id),
    entries = catalog(id);
  return (
    <>
      <div class="crumb">
        <a href="#labs">
          <ArrowLeft size={16} /> Research labs
        </a>
        <Picker
          aria-label="Switch lab"
          value={id}
          onChange={(e) => (location.hash = link(e.target.value))}
        >
          {[...labs]
            .sort((a, b) => labels[a].localeCompare(labels[b]))
            .map((k) => (
              <option value={k}>{labels[k]}</option>
            ))}
        </Picker>
      </div>
      <section class="providerHead">
        <h1>{labels[id]}</h1>
        <p>
          {entries.length} tracked checkpoints · {members.length} evaluated{" "}
          {members.length === 1 ? "model" : "models"}
        </p>
        <p>
          {members.length
            ? "Pilot scores use 63 shared tasks. The timeline also includes unevaluated checkpoints. Different model sizes and training objectives can affect comparisons."
            : "No model from this lab has been evaluated in the pilot. Select a checkpoint to inspect its model card."}
        </p>
      </section>
      {members.length > 0 && (
        <Lineup members={members} rows={rows} id={id} suites={suites} />
      )}
      <Timeline entries={entries} members={members} />
    </>
  );
}
function Lineup({ members, rows, id, suites }) {
  const [metric, setMetric] = useState("score"),
    [selected, choose] = useState(""),
    [other, compare] = useState("");
  const first = members.find((m) => m.slug === selected) || members[0];
  const peer =
    rows.find((m) => m.slug === other && m !== first) ||
    members.find((m) => m !== first) ||
    rows.find((m) => m !== first);
  const [title, value, display] = metrics[metric];
  const order = ["tokens", "cut", "errors"].includes(metric) ? 1 : -1;
  const [history, byDate] = useState(true);
  const dates = Object.fromEntries(watchlist.map((w) => [w.id, w.created]));
  const date = (m) => dates[evaluated[m.slug]];
  const canTrack = members.length > 1 && members.every(date);
  const chronological = canTrack && history;
  const sorted = [...members].sort((a, b) =>
    chronological
      ? date(a).localeCompare(date(b))
      : order * (value(a) - value(b)),
  );
  const delta = Number((value(sorted.at(-1)) - value(sorted[0])).toFixed(1));

  const max =
    metric === "score"
      ? 100
      : metric === "tokens"
        ? Math.max(...rows.map(value))
        : metric === "full"
          ? 63
          : 68;
  const withScores = Object.keys(suites).filter(
    (k) => first.by[k] != null && peer.by[k] != null,
  );
  const wins = first.matched.filter(
    (t) => t.score > peer.matched.find((r) => r.id === t.id).score,
  ).length;
  return (
    <>
      <section class="providerPanel">
        <div class="between">
          <h2>Model lineup</h2>
          <Picker
            aria-label="Ranking metric"
            value={metric}
            onChange={(e) => setMetric(e.target.value)}
          >
            {Object.entries(metrics).map(([k, [name]]) => (
              <option value={k}>{name}</option>
            ))}
          </Picker>
        </div>
        {canTrack && (
          <div class="labTools">
            <div class="switch">
              {["Hub chronology", "By metric"].map((text, i) => (
                <button
                  aria-pressed={history === !i}
                  class={history === !i ? "on" : ""}
                  onClick={() => byDate(!i)}
                >
                  {text}
                </button>
              ))}
            </div>
            {chronological && (
              <strong>
                {title} · {delta > 0 ? "+" : ""}
                {count(delta)} {metric === "score" ? "points" : ""} from first
                to latest
              </strong>
            )}
          </div>
        )}
        <p>
          {chronological
            ? "Ordered by Hub repository creation date, which can precede launch"
            : title + (order === 1 ? " · Lowest first" : " · Highest first")}
          . Select a row to compare it below.
        </p>
        {sorted.map((m) => (
          <div class="providerRow">
            <button aria-pressed={first === m} onClick={() => choose(m.slug)}>
              <strong>
                {m.name}
                {chronological && <small class="labDate">{date(m)}</small>}
              </strong>
              <div class="track">
                <div style={{ width: (value(m) / max) * 100 + "%" }} />
              </div>
              <b>{display(value(m))}</b>
            </button>
            <a href={model(m)} aria-label={"Profile for " + m.name}>
              Profile <ChevronRight size={15} />
            </a>
          </div>
        ))}
      </section>
      <section class="providerPanel">
        <h2>Compare capabilities</h2>
        <p>
          Compare a {labels[id]} model with another model on the same 63 tasks.
        </p>
        <div class="duo">
          {[members, rows].map((list, i) => (
            <Picker
              aria-label={i ? "Reference model" : "Lab model"}
              value={(i ? peer : first).slug}
              onChange={(e) => (i ? compare : choose)(e.target.value)}
            >
              {list.map((m) => (
                <option value={m.slug} disabled={i === 1 && m === first}>
                  {m.name}
                </option>
              ))}
            </Picker>
          ))}
        </div>
        <div class="providerSplit">
          <div class="suiteCompare">
            {withScores.map((k) => (
              <a href={model(first) + "/" + k + "/" + peer.slug}>
                <span>{suites[k]}</span>
                <b>{fmt(first.by[k])}</b>
                <div>
                  <i
                    style={{
                      left: Math.min(first.by[k], peer.by[k]) + "%",
                      width: Math.abs(first.by[k] - peer.by[k]) + "%",
                    }}
                  />
                  <u style={{ left: first.by[k] + "%" }} />
                  <u style={{ left: peer.by[k] + "%" }} />
                </div>
                <b>{fmt(peer.by[k])}</b>
              </a>
            ))}
            <small>
              Scores out of 100 · Select a suite to open the first model’s
              comparison.
            </small>
          </div>
          <aside>
            <h3>
              {first.name} vs. {peer.name}
            </h3>
            <p>
              {first.name} scored higher on {wins} of 63 matched tasks. Its
              median output was {count(first.tokens)} tokens, compared with{" "}
              {count(peer.tokens)} for {peer.name}.
            </p>
            {[first, peer].map((m) => (
              <div class="summaryLink">
                <a href={model(m)}>
                  {m.name} · {fmt(m.score)} ↗
                </a>
                <Attribution m={m} />
              </div>
            ))}
          </aside>
        </div>
      </section>
    </>
  );
}
