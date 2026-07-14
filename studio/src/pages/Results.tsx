import { calibratedResults, provenance, unmeasuredPolicies } from "../calibratedStudy";

/**
 * Recorded-results explorer. The table is transcribed from the thesis
 * document (a unit test proves the match); the plots and raw files are served
 * directly from the recorded dataset directory in results/.
 */
export function Results() {
  return (
    <>
      <p className="kicker">RECORDED EVIDENCE · NOT THIS MACHINE'S LIVE RUN</p>
      <h1>The accepted calibrated study.</h1>
      <p className="dim" style={{ maxWidth: "46rem" }}>
        Six scheduling policies, calibrated cost models, disjoint training and held-out sizes, bootstrap confidence
        intervals. Everything on this page traces to one recorded dataset, named below.
      </p>

      <div className="results-grid" style={{ marginTop: "1rem" }}>
        <section className="panel" aria-label="Held-out comparison table">
          <div className="panel-head">
            <span>Mean held-out regret (oracle = 1.000×)</span>
            <span>lower is better</span>
          </div>
          <table>
            <thead>
              <tr>
                <th>Policy</th>
                <th className="num">Mean</th>
                <th className="num">Median</th>
                <th className="num">Worst</th>
                <th className="num">Oracle wins</th>
                <th className="num">Wrong device</th>
              </tr>
            </thead>
            <tbody>
              {calibratedResults.map((row) => (
                <tr key={row.policy}>
                  <td>{row.policy}</td>
                  <td className="num">{row.meanRegret.toFixed(3)}×</td>
                  <td className="num">{row.medianRegret.toFixed(3)}×</td>
                  <td className="num">{row.worstRegret.toFixed(3)}×</td>
                  <td className="num">{row.oracleWins}</td>
                  <td className="num">{row.wrongDevice}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="panel-body">
            <div className="notice">
              <strong>{unmeasuredPolicies.join(" and ")} are deliberately absent.</strong> Both are implemented in the
              compiler with unit tests, but this dataset predates them. Their regret cannot be quoted until a fresh
              eight-policy training/held-out study is accepted into <code>results/</code>.
            </div>
          </div>
        </section>

        <section className="panel" aria-label="Provenance">
          <div className="panel-head">
            <span>Provenance</span>
            <span>audit trail</span>
          </div>
          <div className="panel-body provenance">
            <div>
              <span>Document</span>
              <code>{provenance.document}</code>
            </div>
            <div>
              <span>Dataset</span>
              <code>{provenance.dataset}</code>
            </div>
            <div>
              <span>Policies measured</span>
              <code>{provenance.policies_measured}</code>
            </div>
            <div>
              <span>Raw artifacts</span>
              <span style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
                <a href="/api/recorded?file=scheduler-regret.csv" download>
                  scheduler-regret.csv
                </a>
                <a href="/api/recorded?file=evaluation.json" download>
                  evaluation.json
                </a>
                <a href="/api/recorded?file=checksums.sha256" download>
                  checksums.sha256
                </a>
              </span>
            </div>
            <p className="faint">
              The table above is transcribed from the thesis document; <code>npm test</code> re-parses that document
              and fails if this page ever drifts from it. Verify integrity with{" "}
              <code>shasum -a 256 -c checksums.sha256</code> inside the dataset directory.
            </p>
          </div>
        </section>
      </div>

      <div className="results-grid" style={{ marginTop: "1rem" }}>
        <section className="panel plot" aria-label="Scheduler regret plot">
          <div className="panel-head">
            <span>scheduler-regret.svg</span>
            <span>rendered by `hto evaluate`</span>
          </div>
          <div className="panel-body">
            <img src="/api/recorded?file=scheduler-regret.svg" alt="Scheduler regret plot from the recorded dataset" />
          </div>
        </section>
        <section className="panel plot" aria-label="Concurrency scaling plot">
          <div className="panel-head">
            <span>concurrency-scaling.svg</span>
            <span>rendered by `hto evaluate`</span>
          </div>
          <div className="panel-body">
            <img
              src="/api/recorded?file=concurrency-scaling.svg"
              alt="Concurrency scaling plot from the recorded dataset"
            />
          </div>
        </section>
      </div>

      <section className="panel" style={{ marginTop: "1rem" }} aria-label="How to reproduce">
        <div className="panel-head">
          <span>Reproduce or extend</span>
          <span>on this Mac</span>
        </div>
        <div className="panel-body">
          <pre>{`# rerun the calibrated publication preset (long-running)
zig-out/bin/hto evaluate --preset=calibrated

# the eight-policy study that would give HEFT and CPOP real numbers
zig-out/bin/hto calibrate <program.hto> --sizes=512,2048,8192,32768,131072,524288,2097152
zig-out/bin/hto study     <program.hto> --calibration=<fit.json>`}</pre>
          <p className="faint">
            See docs: <a href="#/docs/benchmark-suite">benchmark suite</a>,{" "}
            <a href="#/docs/hardware-calibration">hardware calibration</a>,{" "}
            <a href="#/docs/publication-evaluation">publication evaluation</a>.
          </p>
        </div>
      </section>
    </>
  );
}
