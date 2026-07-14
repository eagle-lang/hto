/**
 * The local compiler bridge. Every artifact string sent to the frontend is
 * stdout/stderr of the real `hto` binary or a real file from the repository;
 * failures are reported as failures. Pure logic lives here so it is
 * unit-testable without a dev server (see tests/).
 */
import { spawn } from "node:child_process";
import { readFile } from "node:fs/promises";
import { dirname, normalize, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import type { IncomingMessage } from "node:http";

export const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
export const defaultHtoBinary = resolve(projectRoot, "zig-out/bin/hto");
export const maximumSourceBytes = 64 * 1024;
export const maximumBodyBytes = 3 * 1024 * 1024;

// ---------------------------------------------------------------- process --

export type RunOptions = { binary?: string; timeoutMs?: number; cwd?: string };

/** Spawn the real hto binary (no shell) and resolve its trimmed stdout. */
export function runHto(args: string[], options: RunOptions = {}): Promise<string> {
  const binary = options.binary ?? defaultHtoBinary;
  const timeoutMs = options.timeoutMs ?? 15_000;
  return new Promise((resolveOutput, reject) => {
    const child = spawn(binary, args, {
      cwd: options.cwd ?? projectRoot,
      env: { ...process.env },
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => child.kill("SIGKILL"), timeoutMs);
    child.stdout.on("data", (chunk: Buffer) => {
      if (stdout.length < 256_000) stdout += chunk.toString("utf8");
    });
    child.stderr.on("data", (chunk: Buffer) => {
      if (stderr.length < 256_000) stderr += chunk.toString("utf8");
    });
    child.on("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (code === 0) resolveOutput(stdout.trim());
      else reject(new Error((stderr || stdout || `HTO exited with status ${code}`).trim()));
    });
  });
}

export type CapturedArtifact = { output: string; status: "produced" | "unavailable"; elapsed_ms: number };

/** Like runHto, but a failure becomes a visible "unavailable" artifact. */
export async function captureHto(args: string[], options: RunOptions = {}): Promise<CapturedArtifact> {
  const started = performance.now();
  try {
    return {
      output: await runHto(args, options),
      status: "produced",
      elapsed_ms: Number((performance.now() - started).toFixed(3)),
    };
  } catch (error) {
    return {
      output: error instanceof Error ? error.message : "Artifact generation failed.",
      status: "unavailable",
      elapsed_ms: Number((performance.now() - started).toFixed(3)),
    };
  }
}

// ----------------------------------------------------------------- request --

export type BridgeRequest = {
  source?: unknown;
  example?: unknown;
  size?: unknown;
  width?: unknown;
  height?: unknown;
  pixels_base64?: unknown;
  inputs?: unknown;
};

export function readJson(request: IncomingMessage): Promise<BridgeRequest> {
  return new Promise((resolveBody, reject) => {
    const chunks: Buffer[] = [];
    let length = 0;
    request.on("data", (chunk: Buffer) => {
      length += chunk.length;
      if (length > maximumBodyBytes) {
        reject(new Error("Request is too large."));
        request.destroy();
        return;
      }
      chunks.push(chunk);
    });
    request.on("end", () => {
      try {
        resolveBody(JSON.parse(Buffer.concat(chunks).toString("utf8")));
      } catch {
        reject(new Error("Request body must be valid JSON."));
      }
    });
    request.on("error", reject);
  });
}

export type CompileRequest = { source: string; example: string; size: number; inputs: string[] };

export function parseCompileRequest(body: BridgeRequest): CompileRequest {
  if (typeof body.source !== "string" || Buffer.byteLength(body.source) > maximumSourceBytes)
    throw new Error("HTO source must be a string no larger than 64 KiB.");
  const example = typeof body.example === "string" ? body.example : "Vector addition";
  const size =
    typeof body.size === "number" && Number.isFinite(body.size) ? Math.max(1, Math.floor(body.size)) : 1024;
  const inputs =
    Array.isArray(body.inputs) && body.inputs.every((value) => typeof value === "string")
      ? (body.inputs as string[])
      : [];
  return { source: body.source, example, size, inputs };
}

export type ImageRequest = { width: number; height: number; pixels: Buffer };

export function parseImageRequest(body: BridgeRequest): ImageRequest {
  const width = typeof body.width === "number" ? Math.floor(body.width) : 0;
  const height = typeof body.height === "number" ? Math.floor(body.height) : 0;
  if (width < 1 || height < 1 || width > 512 || height > 512)
    throw new Error("Image dimensions must be between 1 and 512 pixels.");
  if (typeof body.pixels_base64 !== "string") throw new Error("Image pixels are missing.");
  const pixels = Buffer.from(body.pixels_base64, "base64");
  if (pixels.length !== width * height) throw new Error("Image pixel count does not match its dimensions.");
  return { width, height, pixels };
}

// ---------------------------------------------------------------- examples --

/**
 * The studio's example programs are the repository's real .hto files, read
 * from disk at request time so the editor can never drift from the compiler's
 * own test corpus.
 */
export const exampleRegistry: Record<string, string> = {
  "Vector addition": "examples/vector_addition.hto",
  "Reduction sum": "examples/reduction_sum.hto",
  "Heat diffusion": "examples/gallery/heat_diffusion.hto",
  "Dense layer": "examples/gallery/dense_layer.hto",
  "Fork / join DAG": "examples/gallery/fork_join.hto",
};

export async function readExamples(): Promise<Record<string, string>> {
  const entries = await Promise.all(
    Object.entries(exampleRegistry).map(async ([name, path]) => {
      const text = await readFile(resolve(projectRoot, path), "utf8");
      return [name, text] as const;
    }),
  );
  return Object.fromEntries(entries);
}

/** Deterministic generated input values in (0, 1]. */
export function values(count: number, offset = 0): string {
  return Array.from({ length: count }, (_, index) => (((index + offset) % 17) + 1) / 17).join(",");
}

export type ExecutionArguments = { args: string[]; actualSize: number };

/** Maps an example name + requested element count onto valid CLI bindings. */
export function executionArguments(example: string, requestedSize: number): ExecutionArguments {
  if (example === "Heat diffusion") {
    const side = Math.max(4, Math.min(96, Math.floor(Math.sqrt(requestedSize))));
    const count = side * side;
    return {
      actualSize: count,
      args: [`--dim=height=${side}`, `--dim=width=${side}`, `pixels=${values(count)}`],
    };
  }
  if (example === "Dense layer") {
    const dimension = Math.max(2, Math.min(24, Math.floor(Math.cbrt(requestedSize))));
    const matrixSize = dimension * dimension;
    return {
      actualSize: matrixSize * 3,
      args: [
        `--dim=m=${dimension}`,
        `--dim=k=${dimension}`,
        `--dim=n=${dimension}`,
        `activations=${values(matrixSize)}`,
        `weights=${values(matrixSize, 3)}`,
        `bias=${values(matrixSize, 7)}`,
      ],
    };
  }
  if (example === "Reduction sum") {
    const count = Math.max(4, Math.min(4096, requestedSize));
    return { actualSize: count, args: [`values=${values(count)}`] };
  }
  if (example === "Fork / join DAG") {
    const count = Math.max(4, Math.min(4096, requestedSize));
    return { actualSize: count, args: [`input=${values(count)}`] };
  }
  const count = Math.max(4, Math.min(4096, requestedSize));
  return { actualSize: count * 2, args: [`a=${values(count)}`, `b=${values(count, 5)}`] };
}

// --------------------------------------------------------------------- pgm --

export type DecodedPgm = { width: number; height: number; pixels: Buffer };

/** Strict binary P5 PGM decoder. Throws on anything malformed. */
export function decodeP5(file: Buffer): DecodedPgm {
  let offset = 0;
  const token = () => {
    while (offset < file.length) {
      if (file[offset] === 35) {
        while (offset < file.length && file[offset++] !== 10) {
          /* comment */
        }
      } else if (file[offset] <= 32) offset++;
      else break;
    }
    const start = offset;
    while (offset < file.length && file[offset] > 32 && file[offset] !== 35) offset++;
    return file.subarray(start, offset).toString("ascii");
  };
  if (token() !== "P5") throw new Error("HTO returned an unsupported image format.");
  const width = Number(token());
  const height = Number(token());
  const maximum = Number(token());
  // Exactly one whitespace separator follows maxval (CRLF counts as one).
  // Never skip extra low bytes: they are valid dark pixels in the raster.
  if (file[offset] === 13 && file[offset + 1] === 10) offset += 2;
  else if (file[offset] === 10 || file[offset] === 32 || file[offset] === 9) offset++;
  else throw new Error("HTO returned a malformed PGM header.");
  if (!Number.isInteger(width) || !Number.isInteger(height) || maximum !== 255)
    throw new Error("HTO returned an invalid PGM image.");
  const pixels = file.subarray(offset, offset + width * height);
  if (pixels.length !== width * height) throw new Error("HTO returned incomplete image data.");
  return { width, height, pixels };
}

export function encodeP5(width: number, height: number, pixels: Buffer): Buffer {
  return Buffer.concat([Buffer.from(`P5\n${width} ${height}\n255\n`, "ascii"), pixels]);
}

// -------------------------------------------------------------------- docs --

/**
 * Canonical documentation served to the docs viewer. Whitelist + traversal
 * guard: only these repository-relative markdown files are readable.
 */
export const docRegistry: { slug: string; title: string; file: string }[] = [
  { slug: "readme", title: "Overview", file: "docs/README.md" },
  { slug: "getting-started", title: "Getting started", file: "docs/getting-started.md" },
  { slug: "tutorial", title: "Tutorial", file: "docs/tutorial.md" },
  { slug: "language", title: "Language reference", file: "docs/language.md" },
  { slug: "cli", title: "CLI reference", file: "docs/cli.md" },
  { slug: "comparisons", title: "Comparisons", file: "docs/comparisons.md" },
  { slug: "how-to", title: "How-to guides", file: "docs/how-to.md" },
  { slug: "explanation", title: "Explanation", file: "docs/explanation.md" },
  { slug: "scheduling", title: "Scheduling", file: "docs/scheduling.md" },
  { slug: "hybrid-execution", title: "Hybrid execution", file: "docs/hybrid-execution.md" },
  { slug: "fusion", title: "Fusion", file: "docs/fusion.md" },
  { slug: "hardware-calibration", title: "Hardware calibration", file: "docs/hardware-calibration.md" },
  { slug: "benchmark-suite", title: "Benchmark suite", file: "docs/benchmark-suite.md" },
  { slug: "study", title: "Studies", file: "docs/study.md" },
  { slug: "publication-evaluation", title: "Publication evaluation", file: "docs/publication-evaluation.md" },
  { slug: "learning-path", title: "Learning path", file: "docs/learning-path.md" },
];

export function resolveDoc(slug: string): { title: string; file: string } {
  const entry = docRegistry.find((doc) => doc.slug === slug);
  if (!entry) throw new Error("Unknown document.");
  const absolute = normalize(resolve(projectRoot, entry.file));
  if (!absolute.startsWith(projectRoot + sep)) throw new Error("Unknown document.");
  return { title: entry.title, file: absolute };
}

/** Maps repo-relative markdown links (docs/foo.md, foo.md) onto viewer slugs. */
export function docSlugForHref(href: string): string | null {
  const clean = href.replace(/^\.\//, "").replace(/#.*$/, "");
  const withPrefix = clean.startsWith("docs/") ? clean : `docs/${clean}`;
  const entry = docRegistry.find((doc) => doc.file === withPrefix);
  return entry ? entry.slug : null;
}

// ---------------------------------------------------------------- recorded --

/**
 * Files of the accepted recorded dataset that the results explorer may serve.
 * The dataset path is the same one named in docs/thesis/calibrated-results.md
 * (kept in sync by the provenance unit test).
 */
export const recordedDataset = "results/publication/calibrated/evaluation-1783953971892665000";

export const recordedFiles: Record<string, { file: string; type: string }> = {
  "scheduler-regret.svg": { file: `${recordedDataset}/scheduler-regret.svg`, type: "image/svg+xml" },
  "concurrency-scaling.svg": { file: `${recordedDataset}/concurrency-scaling.svg`, type: "image/svg+xml" },
  "scheduler-regret.csv": { file: `${recordedDataset}/scheduler-regret.csv`, type: "text/csv; charset=utf-8" },
  "evaluation.json": { file: `${recordedDataset}/evaluation.json`, type: "application/json; charset=utf-8" },
  "checksums.sha256": { file: `${recordedDataset}/checksums.sha256`, type: "text/plain; charset=utf-8" },
};

export function resolveRecordedFile(name: string): { absolute: string; type: string } {
  const entry = recordedFiles[name];
  if (!entry) throw new Error("Unknown recorded artifact.");
  const absolute = normalize(resolve(projectRoot, entry.file));
  if (!absolute.startsWith(projectRoot + sep)) throw new Error("Unknown recorded artifact.");
  return { absolute, type: entry.type };
}

// ------------------------------------------------------------------ stages --

export type StageTimings = {
  source: string;
  checked: string;
  ast: string;
  graph: string;
  output: string;
  executionInputs: string[];
  checkMs: number;
  graphMs: number;
  executionMs: number;
  llvmArtifact: CapturedArtifact;
  metalArtifact: CapturedArtifact;
};

export type Stage = {
  id: string;
  name: string;
  layer: string;
  visual?: "ast" | "graph";
  elapsed_ms: number;
  status: string;
  ok: boolean;
  input: string;
  output: string;
  notes: string[];
};

/**
 * Six stages, each carrying a real artifact. Notes are fixed explanatory text
 * about what the compiler stage does — never invented measurements.
 */
export function buildStages(t: StageTimings): Stage[] {
  return [
    {
      id: "frontend",
      name: "Parse & analyze",
      layer: "Frontend",
      visual: "ast",
      elapsed_ms: Number(t.checkMs.toFixed(3)),
      status: "passed",
      ok: true,
      input: t.source,
      output: t.ast,
      notes: [
        t.checked || "Program accepted with no diagnostics.",
        "Lexing, parsing, type/shape/effect checking, cycle detection.",
        "@cpu, @gpu, and @auto placement intent preserved.",
      ],
    },
    {
      id: "graph",
      name: "Dependency graph",
      layer: "Graph IR",
      visual: "graph",
      elapsed_ms: Number(t.graphMs.toFixed(3)),
      status: "materialized",
      ok: true,
      input: t.ast,
      output: t.graph,
      notes: [
        "Parameters become read effects; named outputs become write effects.",
        "Producer→consumer edges carry the transferred buffer's identity.",
        "This graph is the scheduler's contract.",
      ],
    },
    {
      id: "llvm",
      name: "LLVM IR (O3)",
      layer: "CPU backend",
      elapsed_ms: t.llvmArtifact.elapsed_ms,
      status: t.llvmArtifact.status,
      ok: t.llvmArtifact.status === "produced",
      input: "Typed kernel operations",
      output: t.llvmArtifact.output,
      notes: [
        "Verified, then optimized with LLVM's standard default<O3> pipeline.",
        "Strict floating-point behavior retained.",
      ],
    },
    {
      id: "metal",
      name: "Metal shaders",
      layer: "GPU backend",
      elapsed_ms: t.metalArtifact.elapsed_ms,
      status: t.metalArtifact.status,
      ok: t.metalArtifact.status === "produced",
      input: "Typed kernel operations",
      output: t.metalArtifact.output,
      notes: [
        "One entry point per GPU-eligible task; buffers mapped to Metal address spaces.",
        "Emission alone does not mean this run executed on the GPU.",
      ],
    },
    {
      id: "runtime",
      name: "Execute (CPU oracle)",
      layer: "Runtime",
      elapsed_ms: Number(t.executionMs.toFixed(3)),
      status: "executed",
      ok: true,
      input: t.executionInputs.join("\n"),
      output: t.output,
      notes: [
        "Bindings parsed, shapes resolved, buffers validated before execution.",
        "The deterministic reference interpreter defines correct answers; it ignores placement.",
      ],
    },
  ];
}
