import { useEffect, useRef, useState } from "preact/hooks";
import { animate, stagger } from "motion";
import { ArrowRight, Code2, Shapes, Waypoints, Compass } from "lucide-preact";
const fields = [
  [
    "Reasoning",
    Compass,
    "Can a model still find the shortest route when one road can close? We change a constraint and check whether the solution survives.",
    "logic",
  ],
  [
    "Creative code",
    Shapes,
    "Can a model turn a brief into a working interface? Inspect rendered pages, generative drawings and games alongside the code that produced them.",
    "webdev",
  ],
  [
    "Programming",
    Code2,
    "Can it fix a race condition or reconstruct a ledger? Executable checks put the proposed solution through concrete cases.",
    "coding",
  ],
  [
    "Tool use",
    Waypoints,
    "Can a model recover from an interrupted reservation without booking twice? We check what actually changed in the simulated environment.",
    "agentic_tools",
  ],
];
function Instrument({ field }) {
  const ref = useRef(null);
  useEffect(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const a = animate(
      ref.current.querySelectorAll(".trace"),
      { pathLength: [0, 1], opacity: [0, 1] },
      { duration: 0.85, delay: stagger(0.021) },
    );
    return () => a.stop();
  }, [field]);
  return (
    <svg
      viewBox="0 0 540 420"
      class="instrument"
      aria-label="Animated geometric interpretation of the four evaluation areas"
      ref={ref}
    >
      <defs>
        <pattern
          id="dotsA"
          width="14"
          height="14"
          patternUnits="userSpaceOnUse"
        >
          <circle cx="3" cy="3" r=".95" fill="#c5cabb" />
        </pattern>
      </defs>
      <rect width="540" height="420" fill="url(#dotsA)" />
      <g transform="translate(270 208)">
        <circle r="183" fill="none" stroke="#94a99a" stroke-dasharray="2 6" />
        <g class="dial">
          {Array.from({ length: 72 }, (_, i) => (
            <path
              transform={"rotate(" + i * 5 + ")"}
              stroke="#304d41"
              d={"M0 -190v" + (i % 6 ? 4 : 10)}
            />
          ))}
        </g>
        <g class="breathe" key={field}>
          {Array.from({ length: 34 }, (_, i) => {
            return (
              <path
                class="trace"
                fill="none"
                stroke={i < 11 ? "#c13758" : "#164d3a"}
                strokeWidth="1.45"
                transform={"rotate(" + (i * 5.3 + field * 18) + ")"}
                d={
                  [
                    "M0 -162 Q130 -70 75 0 Q130 70 0 162 Q-130 70 -75 0 Q-130 -70 0 -162Z",
                    "M-156 0 C-112 -205 115 184 156 0 C112 205 -115 -184 -156 0Z",
                    "M-125 -80 L0 -155 L125 -80 L125 80 L0 155 L-125 80Z",
                    "M-155 0 Q-155 -90 -50 -65 Q30 -30 0 -160 Q155 -130 135 0 Q130 115 0 160 Q-150 80 -155 0Z",
                  ][field]
                }
              />
            );
          })}
        </g>
        <circle fill="#17372f" r="30" />
        <text
          y="5"
          text-anchor="middle"
          style={{ fill: "white", fontSize: 15 }}
        >
          0{field + 1}
        </text>
        <g class="cursor">
          <circle
            cy="-183"
            r="8"
            fill="#c13758"
            stroke="white"
            stroke-width="2"
          />
        </g>
      </g>
    </svg>
  );
}
export function About({ guide }) {
  const [field, set] = useState(0);
  useEffect(() => {
    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    const timer = setTimeout(() => {
      if (!reduced.matches) set((field + 1) % fields.length);
    }, 5400);
    const change = () => {
      if (!reduced.matches) set((field + 1) % fields.length);
    };
    reduced.addEventListener("change", change);
    return () => {
      clearTimeout(timer);
      reduced.removeEventListener("change", change);
    };
  }, [field]);
  const [name, , detail, suite] = fields[field];
  return (
    <div class="about">
      <section class="mission">
        <div>
          <h1>
            What can a small model <em>really do?</em>
          </h1>
          <p>
            We test language models that can run on your own hardware. Explore
            what they solve, what they build and how many tokens they spend
            getting there.
          </p>
          <div class="actions">
            <a class="primary" href="#gallery">
              Explore outputs <ArrowRight size={17} />
            </a>
            <a href="#leaderboard">Leaderboard ↗</a>
          </div>
        </div>
        <figure>
          <Instrument field={field} />
          <figcaption>
            {name}
            {fields.map(([title], i) => (
              <button
                aria-label={title}
                class={"pip " + (field === i ? "live" : "")}
                onClick={() => {
                  set(i);
                }}
              />
            ))}
          </figcaption>
        </figure>
      </section>
      <section class="lab">
        <h2>From reasoning to working code</h2>
        <div class="bench">
          <div>
            {fields.map(([label, Symbol], i) => (
              <button
                class={i === field ? "chosen" : ""}
                onClick={() => {
                  set(i);
                }}
              >
                <Symbol size={21} />
                {label}
                <ArrowRight size={17} />
              </button>
            ))}
          </div>
          <div class="example" key={field}>
            <div class="sketch">
              <svg viewBox="0 0 245 140" aria-hidden="true">
                {Array.from({ length: 10 }, (_, i) => (
                  <path
                    class="wire"
                    style={{ animationDelay: i * 0.11 + "s" }}
                    d={
                      [
                        "M12 108 L72 38 L134 86 L226 20",
                        "M12 70 C76 -66 132 202 230 50",
                        "M10 114 H60 V48 H140 V90 H190 V25 H231",
                        "M15 30 C112 30 145 112 230 112",
                      ][field]
                    }
                    transform={"translate(0 " + (i - 5) * 3 + ")"}
                    stroke={i === 5 ? "#c13758" : "#22533c"}
                    strokeWidth={i === 5 ? 3 : 1}
                    fill="none"
                  />
                ))}
              </svg>
            </div>
            <div>
              <h3>{name}</h3>
              <p>{detail}</p>
              <a href={"#gallery/" + suite}>Inspect real answers ↗</a>
            </div>
          </div>
        </div>
      </section>
      <section class="purpose">
        <h2>One harness, two kinds of evidence</h2>
        <p>
          Our focus is models under 50 billion total parameters. Larger
          reference models help us see where smaller ones close the gap. The
          public pilot covers 68 tasks across eight models.
        </p>
        <div class="paths">
          {[
            [
              "Output gallery",
              "Inspect answers to the same prompt side by side, switch between models and explore their code without seeing scores.",
              "gallery",
            ],
            [
              "Leaderboard",
              "Compare the same pilot models by capability and explore each lab’s releases. The preview uses public scores until a private cohort is ready.",
              "leaderboard",
            ],
          ].map(([title, text, path]) => (
            <a href={"#" + path}>
              <div class="flow">
                <i />
                <i />
                <i />
              </div>
              <h3>{title} ↗</h3>
              <p>{text}</p>
            </a>
          ))}
        </div>
        <details id="scoring">
          <summary>How scoring and comparisons work</summary>
          {guide}
        </details>
      </section>
    </div>
  );
}
