# HTO Studio

The local companion app for the HTO compiler: a code editor with a replayable
stage-by-stage record of real compilation, a recorded-results explorer, an
image lab running the real blur pipeline, and a viewer for the canonical
`docs/` markdown.

Honesty contract: **nothing is simulated.** Every artifact on screen is the
stdout of the real `hto` binary or a real file from this repository. Scheduler
statistics come from one named recorded dataset, and a unit test fails the
build if the UI's numbers ever drift from the thesis document that declares
that dataset.

## Run locally (macOS, Apple Silicon)

Build the compiler once from the repository root, then start the studio:

```console
zig build
cd studio
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

## Test

```console
npm test
```

Covers the bridge (process handling, input generation, PGM decoding, request
validation, doc/dataset whitelists, stage construction) and the provenance
lock between the results page and `docs/thesis/calibrated-results.md`.

## Architecture

- `server/hto.ts` — all bridge logic as a plain testable module: spawns
  `zig-out/bin/hto` (no shell), whitelists the docs and recorded-dataset files
  it may serve, reads example programs from the repository's real `.hto`
  files.
- `vite.config.ts` — thin dev-server endpoints over that module:
  `/api/compile-run`, `/api/image-blur`, `/api/examples`, `/api/docs`,
  `/api/doc`, `/api/recorded`.
- `src/pages/` — Studio (editor + stage replay), Results (recorded study +
  provenance + dataset artifacts), ImageLab (`demo-pgm --backend=auto`),
  DocsView (renders `docs/*.md` via marked; single source of truth).
- `tests/` — Vitest suites; run without a dev server or built compiler.

The production `dist/` from `npm run build` is a static bundle without a
compiler service; the studio is intended to run locally via `npm run dev`
next to a built `hto` binary.

Design: JetBrains Mono throughout, dark precision-instrument theme, color
only for meaning (CPU blue, GPU teal, warnings amber, failures red),
responsive to 390 px, `prefers-reduced-motion` respected.
