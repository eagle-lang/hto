import { useEffect, useRef, useState } from "react";
import { api, type RunResult } from "../api";

/**
 * Honesty contract: before a run this page describes what will happen; after
 * a run it shows only artifacts produced by the real `hto` binary. Nothing is
 * simulated client-side.
 */
export function Studio() {
  const [examples, setExamples] = useState<Record<string, string>>({});
  const [example, setExample] = useState("Vector addition");
  const [source, setSource] = useState("");
  const [size, setSize] = useState(16384);
  const [bindings, setBindings] = useState("");
  const [result, setResult] = useState<RunResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    const shortcut = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
        event.preventDefault();
        if (!running && source) void run();
      }
    };
    addEventListener("keydown", shortcut);
    return () => removeEventListener("keydown", shortcut);
  });

  useEffect(() => {
    api
      .examples()
      .then((payload) => {
        setExamples(payload.examples);
        if (payload.examples["Vector addition"]) setSource(payload.examples["Vector addition"]);
      })
      .catch((cause) => setError(cause instanceof Error ? cause.message : "Failed to load examples."));
  }, []);

  function choose(name: string) {
    setExample(name);
    setSource(examples[name] ?? "");
    setResult(null);
    setError(null);
  }

  async function run() {
    setRunning(true);
    setError(null);
    try {
      const inputs = bindings
        .split(/\n+/)
        .map((value) => value.trim())
        .filter(Boolean);
      setResult(await api.compileRun({ source, example, size, inputs }));
    } catch (cause) {
      setResult(null);
      setError(cause instanceof Error ? cause.message : "Compilation failed.");
    } finally {
      setRunning(false);
    }
  }

  return (
    <>
      <div className="studio-intro">
        <div>
          <p className="kicker">COMPILER WORKBENCH · LOCAL EXECUTION</p>
          <h1>Trace HTO from source to scheduled execution.</h1>
          <p className="dim">
            Edit real HTO, compile it through the native toolchain, inspect every intermediate artifact, and export a
            reproducible run record for analysis or demonstration.
          </p>
        </div>
        <div className="runtime-health" aria-label="Runtime capabilities">
          <span><i className="health-dot" /> compiler connected</span>
          <span>LLVM 21</span>
          <span>Metal-aware</span>
          <span>local process sandbox</span>
        </div>
      </div>

      <div className="example-strip" role="tablist" aria-label="Example programs">
        <span className="label">EXAMPLES</span>
        {Object.keys(examples).map((name) => (
          <button key={name} className={example === name ? "active" : ""} onClick={() => choose(name)}>
            {name}
          </button>
        ))}
      </div>

      <div className="workbench">
        <section className="panel source-panel" aria-label="Editor">
          <div className="panel-head">
            <span className="file-tab"><b>HTO</b> main.hto <em>●</em></span>
            <span>{source.split("\n").length} lines · UTF-8 · spaces: 4</span>
          </div>
          <Editor value={source} onChange={setSource} />
          <div className="editor-status">
            <span>HTO language mode</span><span>Ln {source.split("\n").length}, Col 1</span><span>No client-side simulation</span>
          </div>
        </section>

        <aside className="panel run-panel" aria-label="Run controls">
          <div className="panel-head">
            <span>Execute</span>
            <span className="tag cpu">native cli</span>
          </div>
          <div className="panel-body controls">
            <label>
              Generated input elements <output>{size.toLocaleString()}</output>
            </label>
            <input
              type="range"
              min={1024}
              max={1048576}
              step={1024}
              value={size}
              onChange={(event) => setSize(Number(event.target.value))}
              aria-label="Generated input elements"
            />
            <label htmlFor="bindings">Custom runtime bindings</label>
            <textarea
              id="bindings"
              value={bindings}
              onChange={(event) => setBindings(event.target.value)}
              placeholder={"Optional; one per line\na=1,2,3\nb=4,5,6\n--dim=n=3"}
            />
            <button className="btn primary" disabled={running || !source} onClick={run}>
              {running ? "Compiling…" : "▶ Compile & run"}
            </button>
            <span className="shortcut">⌘/Ctrl + Enter</span>
            <p className="faint">
              One deterministic pass: check → inspect-ast → inspect → emit-llvm → emit-metal → run. Custom bindings
              replace generated example inputs. Measured multi-policy statistics live on the Results page, with their
              dataset named.
            </p>
            {error && (
              <div className="error-box" role="alert">
                {error}
              </div>
            )}
          </div>
          <div className="security-note">
            <strong>Execution boundary</strong>
            <span>64 KiB source limit · 15 s process timeout · no shell invocation · local files only</span>
          </div>
        </aside>
      </div>

      {result ? (
        <StageStudio result={result} key={result.elapsed_ms} />
      ) : (
        !error && (
          <section className="panel" style={{ marginTop: "1rem" }}>
            <div className="panel-head">
              <span>Stage studio</span>
              <span>waiting for a run</span>
            </div>
            <div className="panel-body">
              <p className="dim">
                Compile a program and this area becomes a replayable record of the run: five stages, each with the
                exact artifact the compiler produced, timed locally on your machine.
              </p>
            </div>
          </section>
        )
      )}
    </>
  );
}

function Editor({ value, onChange }: { value: string; onChange(next: string): void }) {
  const gutter = value.split("\n").map((_, index) => index + 1).join("\n");
  const code = useRef<HTMLPreElement>(null);
  const textarea = useRef<HTMLTextAreaElement>(null);
  function syncScroll() {
    if (!code.current || !textarea.current) return;
    code.current.scrollTop = textarea.current.scrollTop;
    code.current.scrollLeft = textarea.current.scrollLeft;
  }
  return (
    <div className="editor">
      <div className="gutter" aria-hidden="true">
        {gutter}
      </div>
      <div className="code-layer">
      <pre ref={code} className="highlight" aria-hidden="true"><code>{highlightHto(value)}</code></pre>
      <textarea ref={textarea}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onScroll={syncScroll}
        spellCheck={false}
        aria-label="HTO source editor"
      />
      </div>
    </div>
  );
}

function highlightHto(source: string) {
  const token = /(\b(?:task|pipeline|fn|parallel|for|in|if|else|return|let|var|array|matrix|true|false)\b|@(?:auto|cpu|gpu)\b|\b(?:f32|f64|i32|i64|u32|u64|bool)\b|\b\d+(?:\.\d+)?\b|#[^\n]*|"[^"\n]*")/g;
  return source.split(token).map((part, index) => {
    let kind = "";
    if (/^#/.test(part)) kind = "comment";
    else if (/^@/.test(part)) kind = "annotation";
    else if (/^(?:f32|f64|i32|i64|u32|u64|bool)$/.test(part)) kind = "type";
    else if (/^\d/.test(part)) kind = "number";
    else if (/^"/.test(part)) kind = "string";
    else if (/^(?:task|pipeline|fn|parallel|for|in|if|else|return|let|var|array|matrix|true|false)$/.test(part)) kind = "keyword";
    return kind ? <span className={`syntax-${kind}`} key={index}>{part}</span> : part;
  });
}

function StageStudio({ result }: { result: RunResult }) {
  const [active, setActive] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const stage = result.stages[active];
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  useEffect(() => {
    if (!playing) return;
    timer.current = setTimeout(() => {
      setActive((current) => {
        if (current >= result.stages.length - 1) {
          setPlaying(false);
          return current;
        }
        return current + 1;
      });
    }, 1500 / speed);
    return () => clearTimeout(timer.current);
  }, [playing, active, speed, result.stages.length]);

  function jump(index: number) {
    setPlaying(false);
    setActive(index);
  }

  return (
    <section className="panel" style={{ marginTop: "1rem" }} aria-label="Stage studio">
      <div className="panel-head">
        <span>Stage studio — one run, end to end</span>
        <div className="replay">
          <button className="btn small" onClick={() => { setActive(0); setPlaying(true); }} title="Restart">
            ↺
          </button>
          <button className="btn small" onClick={() => setPlaying((value) => !value)}>
            {playing ? "❚❚ pause" : "▶ play"}
          </button>
          <button className="btn small" onClick={() => jump(Math.max(0, active - 1))} aria-label="Previous stage">
            ←
          </button>
          <button
            className="btn small"
            onClick={() => jump(Math.min(result.stages.length - 1, active + 1))}
            aria-label="Next stage"
          >
            →
          </button>
          <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))} aria-label="Replay speed">
            <option value={0.5}>0.5×</option>
            <option value={1}>1×</option>
            <option value={2}>2×</option>
            <option value={4}>4×</option>
          </select>
        </div>
      </div>
      <div className="progress" aria-hidden="true">
        <i style={{ width: `${((active + 1) / result.stages.length) * 100}%` }} />
      </div>
      <div className="artifact-tabs" role="tablist" aria-label="Compiler artifacts">
        {result.stages.map((item, index) => (
          <button role="tab" aria-selected={index === active} className={index === active ? "active" : ""} onClick={() => jump(index)} key={item.id}>
            {item.layer}<span className={item.ok ? "tab-ok" : "tab-bad"}>{item.ok ? "●" : "!"}</span>
          </button>
        ))}
      </div>
      <div className="stage-grid">
        <nav className="stage-rail" aria-label="Stages">
          {result.stages.map((item, index) => (
            <button
              key={item.id}
              className={`stage ${index === active ? "active" : ""} ${index < active ? "done" : ""} ${item.ok ? "" : "failed"}`}
              onClick={() => jump(index)}
              aria-current={index === active}
            >
              <span className="index">{String(index + 1).padStart(2, "0")}</span>
              <span className="name">
                <small>{item.layer}</small>
                {item.name}
              </span>
              <time>{item.elapsed_ms.toFixed(2)} ms</time>
            </button>
          ))}
        </nav>
        <div className="panel-body artifact">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: "0.5rem" }}>
            <h3 style={{ margin: 0 }}>
              {stage.layer}: {stage.name}
            </h3>
            <span className={`tag ${stage.ok ? "ok" : "bad"}`}>{stage.status}</span>
          </div>
          {stage.visual === "graph" && <DagView value={stage.output} />}
          <pre tabIndex={0} aria-label={`${stage.name} artifact`}>{stage.output || "No textual output."}</pre>
          <div className="notes">
            {stage.notes.map((note) => (
              <p key={note}>{note}</p>
            ))}
          </div>
        </div>
      </div>
      <div className="panel-head" style={{ borderTop: "1px solid var(--hairline)", borderBottom: "none" }}>
        <span>
          run summary — {result.elapsed_ms} ms · {result.actual_elements.toLocaleString()} elements ·{" "}
          {result.backend}
        </span>
        <ExportButton result={result} />
      </div>
    </section>
  );
}

function DagView({ value }: { value: string }) {
  const tasks = [...value.matchAll(/Task\s+([A-Za-z_]\w*)/g)].map((match) => match[1]);
  const edges = [...value.matchAll(/([A-Za-z_]\w*)\s+--([^>]+)-->\s+([A-Za-z_]\w*)/g)].map((match) => ({
    from: match[1],
    buffer: match[2],
    to: match[3],
  }));
  const externals =
    value
      .match(/External buffers?:\s*([^\n]+)/)?.[1]
      ?.split(",")
      .map((item) => item.trim())
      .filter(Boolean) ?? [];
  return (
    <div className="dag" aria-label="Dependency graph rendered from hto inspect output">
      {externals.length > 0 && (
        <div className="externals">
          <small>external</small>
          {externals.join(", ")}
        </div>
      )}
      {tasks.map((task, index) => (
        <span key={task} style={{ display: "contents" }}>
          {(index > 0 || externals.length > 0) && (
            <span className="edge">
              {index > 0 && <span>{edges.find((edge) => edge.to === task)?.buffer ?? ""}</span>}
              <b>→</b>
            </span>
          )}
          <div className="node">
            <small>task</small>
            {task}
          </div>
        </span>
      ))}
    </div>
  );
}

function ExportButton({ result }: { result: RunResult }) {
  function exportJson() {
    const blob = new Blob([JSON.stringify({ schema_version: 3, ...result }, null, 2)], {
      type: "application/json",
    });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "hto-run.json";
    link.click();
    URL.revokeObjectURL(link.href);
  }
  return (
    <button className="btn small" onClick={exportJson}>
      export json ↓
    </button>
  );
}
