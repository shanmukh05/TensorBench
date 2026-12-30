import { Picker } from "./picker";
import { useEffect, useState, useRef } from "preact/hooks";
import {
  ChevronLeft,
  ChevronRight,
  X,
  Maximize2,
  ArrowLeftRight,
} from "lucide-preact";
const url = (key) => import.meta.env.BASE_URL + "pilot/" + key;
const preview = "web_02_retro_os";
let catalog;
const load = () => (catalog ??= fetch(url("index.json")).then((r) => r.json()));
function useText(key, has) {
  const [value, set] = useState("");
  useEffect(() => {
    let live = true;
    if (has)
      fetch(url(key + ".txt"))
        .then((r) => {
          if (!r.ok) throw Error();
          return r.text();
        })
        .then((text) => {
          if (live) set(text);
        })
        .catch(() => {
          if (live) set("Output unavailable");
        });
    return () => {
      live = false;
    };
  }, [key, has]);
  return value;
}
function Entry({ m, t, entry, open, large = false, source, show }) {
  const id = m.slug + "-" + t.id;
  const text = useText(id, entry?.text && (source || !entry.image));
  const content =
    entry?.image && !source ? (
      <img
        loading="lazy"
        src={url(id + ".png")}
        alt={m.name + " rendered " + t.title}
      />
    ) : (
      <pre>
        {entry?.text
          ? text || "Loading response…"
          : !entry
            ? "No local pilot archive available"
            : "No saved response"}
      </pre>
    );
  const [notice, notify] = useState("");
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      notify("Copied");
    } catch {
      notify("Select text to copy");
    }
  }
  return (
    <article class={"output " + (large ? "full" : "")}>
      <div class="outputTitle">
        <span>{m.name}</span>
        {entry?.image && entry.text && (
          <button onClick={() => show(!source)}>
            {source ? "Show render" : "View source"}
          </button>
        )}
      </div>
      {large ? (
        <div class="largebody">{content}</div>
      ) : (
        <button
          class="thumb"
          onClick={open}
          aria-label={"Inspect " + m.name + " " + t.title}
        >
          {content}
          <Maximize2 size={17} />
        </button>
      )}
      <div class="outputTitle">
        <small>{formats[t.mode] || t.mode}</small>
        {large ? (
          text &&
          (source || !entry.image) && (
            <button onClick={copy}>{notice || "Copy text"}</button>
          )
        ) : (
          <button onClick={open}>Inspect ↗</button>
        )}
      </div>
    </article>
  );
}
const formats = {
  python: "Python",
  json: "JSON",
  html: "HTML",
  text: "Text",
  strudel: "Strudel",
  tool_calls: "Tool calls",
  glsl: "GLSL",
  p5js: "p5.js",
  svg: "SVG",
};
export function Gallery({ rows, suites, initial = "" }) {
  const models = rows
    .map(({ name, slug }) => ({ name, slug }))
    .sort((a, b) => a.name.localeCompare(b.name));
  const [suite, change] = useState(
      Object.hasOwn(suites, initial) ? initial : "",
    ),
    [format, filter] = useState(""),
    [pair, pin] = useState([models[0].slug, models[1].slug]),
    [compare, toggle] = useState(false),
    [id, set] = useState(preview),
    [chosen, open] = useState(null),
    [assets, store] = useState(null);
  const dialog = useRef();
  useEffect(() => {
    load()
      .then(store)
      .catch(() => store({}));
  }, []);
  const tasks = rows[0].data
    .map(({ id, title, mode, suite }) => ({ id, title, mode, suite }))
    .filter((t) => !suite || t.suite === suite);
  const modes = [...new Set(tasks.map((t) => t.mode))].sort();
  const options = tasks
    .filter((t) => !format || format === t.mode)
    .sort((a, b) => a.title.localeCompare(b.title));
  const task = options.find((t) => t.id === id) || options[0];
  const list = compare
    ? pair.map((slug) => models.find((m) => m.slug === slug))
    : models;
  const step = (dir) =>
    set(
      options[(options.indexOf(task) + dir + options.length) % options.length]
        .id,
    );
  const move = (dir) => open((chosen + dir + list.length) % list.length);
  const [sources, setSources] = useState({});
  const card = (i, large = false) => {
    const m = list[i],
      key = m.slug + "-" + task.id;
    return (
      <Entry
        m={m}
        t={task}
        entry={assets?.gallery?.[key]}
        key={key}
        large={large}
        source={sources[key]}
        show={(value) => setSources({ ...sources, [key]: value })}
        open={() => {
          open(i);
          dialog.current.showModal();
        }}
      />
    );
  };
  return (
    <section class="gallery directory">
      <h1>Output gallery</h1>
      <p>
        Explore public responses to the same prompt. Inspect a render, read the
        source or keep two models side by side as you switch tasks.
      </p>
      <div class="labTools">
        <div class="galleryFilters">
          <Picker
            aria-label="Output suite"
            value={suite}
            onChange={(e) => {
              change(e.target.value);
              filter("");
            }}
          >
            <option value="">All suites</option>
            {Object.entries(suites).map(([k, v]) => (
              <option value={k}>{v}</option>
            ))}
          </Picker>
          <Picker
            aria-label="Output format"
            value={format}
            onChange={(e) => filter(e.target.value)}
          >
            <option value="">All formats</option>
            {modes.map((k) => (
              <option value={k}>{formats[k] || k}</option>
            ))}
          </Picker>
        </div>
        <div class="switch">
          {["All models", "Compare two"].map((name, i) => (
            <button
              class={compare === !!i ? "on" : ""}
              aria-pressed={compare === !!i}
              onClick={() => toggle(!!i)}
            >
              {name}
            </button>
          ))}
        </div>
      </div>
      <div class="taskchooser">
        <button aria-label="Previous task" onClick={() => step(-1)}>
          <ChevronLeft size={21} />
        </button>
        <Picker
          aria-label="Public task"
          value={task.id}
          onChange={(e) => set(e.target.value)}
        >
          {options.map((t) => (
            <option value={t.id}>{t.title}</option>
          ))}
        </Picker>
        <button aria-label="Next task" onClick={() => step(1)}>
          <ChevronRight size={21} />
        </button>
      </div>
      <div class="between">
        <small>
          {suites[task.suite]} · {formats[task.mode]} · Task{" "}
          {options.indexOf(task) + 1} of {options.length}
        </small>
      </div>
      {assets?.prompts?.[task.id] && (
        <details class="prompt">
          <summary>Read prompt</summary>
          <pre>{assets.prompts[task.id]}</pre>
        </details>
      )}
      {compare && (
        <div class="selectPair">
          {pair.map((slug, i) => (
            <>
              {i === 1 && (
                <button
                  aria-label="Swap models"
                  onClick={() => pin([...pair].reverse())}
                >
                  <ArrowLeftRight size={18} />
                </button>
              )}
              <Picker
                aria-label={i ? "Right model" : "Left model"}
                value={slug}
                onChange={(e) =>
                  pin(pair.map((s, j) => (i === j ? e.target.value : s)))
                }
              >
                {models
                  .filter((m) => m.slug !== pair[1 - i])
                  .map((m) => (
                    <option value={m.slug}>{m.name}</option>
                  ))}
              </Picker>
            </>
          ))}
        </div>
      )}
      {assets === null ? (
        <p>Loading public archive…</p>
      ) : (
        <div class="grid">{list.map((_, i) => card(i))}</div>
      )}
      <dialog
        ref={dialog}
        onClose={() => open(null)}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft") move(-1);
          if (e.key === "ArrowRight") move(1);
        }}
      >
        {chosen != null && list[chosen] && (
          <>
            <div class="between">
              <h3>{task.title}</h3>
              <button aria-label="Close" onClick={() => dialog.current.close()}>
                <X />
              </button>
            </div>
            {card(chosen, true)}
            <div class="between">
              <button onClick={() => move(-1)}>← Previous</button>
              <small>
                {chosen + 1} / {list.length}
              </small>
              <button onClick={() => move(1)}>Next →</button>
            </div>
          </>
        )}
      </dialog>
    </section>
  );
}
