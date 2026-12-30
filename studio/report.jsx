import { useState } from "preact/hooks";
import { FileText, Printer, Download } from "lucide-preact";
import reports from "./reports.json";

export function ModelReport({ m }) {
  const report = reports[m.slug],
    [view, set] = useState(0);
  const panels = [
    ["Strengths", "excels", "advantages"],
    ["Limitations", "fails", "pitfalls"],
  ];
  function download() {
    const link = document.createElement("a");
    const text = JSON.stringify(
      {
        model: m.name,
        checkpoint: m.checkpoint,
        source: "frontier_v2 · archived narrative, full pilot",
        report,
      },
      null,
      2,
    );
    link.href = URL.createObjectURL(
      new Blob([text], { type: "application/json" }),
    );
    link.download = m.slug + "-report.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  return (
    <section class="modelReport" id="report">
      <div class="between">
        <h2>Model report</h2>
        {report && (
          <div class="reportTools">
            <button class="export" onClick={() => window.print()}>
              <Printer size={16} /> Print
            </button>
            <button class="export" onClick={download}>
              <Download size={16} /> JSON
            </button>
          </div>
        )}
      </div>
      {report ? (
        <>
          <div class="printName">
            {m.name} · {m.checkpoint}
          </div>
          <p class="reportScope">
            <FileText size={16} /> Archived Frontier v2 analysis. Scores here
            cover the full pilot and can differ from the 63-task comparison.
            Historical speed estimates include different serving conditions.
          </p>
          <h3>{report.headline}</h3>
          <p>{report.overview}</p>
          <div class="recommend">
            <div>
              <h4>Best for</h4>
              <p>{report.best_for}</p>
            </div>
            <div>
              <h4>Use caution with</h4>
              <p>{report.avoid_for}</p>
            </div>
          </div>
          <div class="viewtabs">
            {panels.map(([title], i) => (
              <button aria-pressed={view === i} onClick={() => set(i)}>
                {title}
              </button>
            ))}
          </div>
          {panels.map(([title, first, second], i) => (
            <div class="reportLists" hidden={view !== i}>
              <div>
                <h4>{i ? "Observed failures" : "Strong results"}</h4>
                <ul>
                  {report[first].map((line) => (
                    <li>{line}</li>
                  ))}
                </ul>
              </div>
              <div>
                <h4>{i ? "Pitfalls" : "Advantages"}</h4>
                <ul>
                  {report[second].map((line) => (
                    <li>{line}</li>
                  ))}
                </ul>
              </div>
            </div>
          ))}
        </>
      ) : (
        <p>No evaluation report is available for this model.</p>
      )}
    </section>
  );
}
