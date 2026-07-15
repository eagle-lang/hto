import { describe, expect, it } from "vitest";
import {
  buildStages,
  decodeP5,
  docRegistry,
  docSlugForHref,
  encodeP5,
  exampleRegistry,
  executionArguments,
  parseCompileRequest,
  parseImageRequest,
  readExamples,
  resolveDoc,
  resolveRecordedFile,
  runHto,
  values,
} from "../server/hto";

describe("values", () => {
  it("is deterministic and bounded in (0, 1]", () => {
    const first = values(64);
    expect(values(64)).toBe(first);
    for (const value of first.split(",").map(Number)) {
      expect(value).toBeGreaterThan(0);
      expect(value).toBeLessThanOrEqual(1);
    }
  });

  it("shifts with the offset so operand buffers differ", () => {
    expect(values(8)).not.toBe(values(8, 5));
  });
});

describe("executionArguments", () => {
  it("clamps vector examples to at most 4096 elements per operand", () => {
    const generated = executionArguments("Vector addition", 1_000_000);
    expect(generated.actualSize).toBe(4096 * 2);
    expect(generated.args[0].slice(2).split(",")).toHaveLength(4096);
  });

  it("enforces a minimum workload of 4 elements", () => {
    expect(executionArguments("Reduction sum", 1).args[0].slice("values=".length).split(",")).toHaveLength(4);
  });

  it("makes heat diffusion a square grid with matching --dim bindings", () => {
    const generated = executionArguments("Heat diffusion", 10_000);
    const side = 96; // server safety cap for generated two-dimensional workloads
    expect(generated.args[0]).toBe(`--dim=height=${side}`);
    expect(generated.args[1]).toBe(`--dim=width=${side}`);
    expect(generated.actualSize).toBe(side * side);
  });

  it("gives dense layer three operands with m, k, n bound", () => {
    const generated = executionArguments("Dense layer", 1_000);
    const dimension = Math.floor(Math.cbrt(1_000));
    expect(generated.args.slice(0, 3)).toEqual([
      `--dim=m=${dimension}`,
      `--dim=k=${dimension}`,
      `--dim=n=${dimension}`,
    ]);
  });

  it("covers every example in the registry", () => {
    for (const name of Object.keys(exampleRegistry)) {
      expect(executionArguments(name, 4096).args.length).toBeGreaterThan(0);
    }
  });
});

describe("examples", () => {
  it("reads every registered example from the real repository files", async () => {
    const examples = await readExamples();
    for (const name of Object.keys(exampleRegistry)) {
      expect(examples[name]).toContain("task ");
      expect(examples[name]).toContain("pipeline ");
    }
  });
});

describe("docs registry", () => {
  it("resolves every whitelisted slug to a file inside the repository", () => {
    for (const doc of docRegistry) {
      expect(() => resolveDoc(doc.slug)).not.toThrow();
    }
  });

  it("rejects unknown slugs and traversal attempts", () => {
    expect(() => resolveDoc("nope")).toThrow(/Unknown/);
    expect(() => resolveDoc("../../etc/passwd")).toThrow(/Unknown/);
  });

  it("maps relative markdown links onto slugs", () => {
    expect(docSlugForHref("getting-started.md")).toBe("getting-started");
    expect(docSlugForHref("./tutorial.md")).toBe("tutorial");
    expect(docSlugForHref("docs/cli.md")).toBe("cli");
    expect(docSlugForHref("cli.md#exit-codes")).toBe("cli");
    expect(docSlugForHref("https://example.com/x.md")).toBeNull();
  });
});

describe("recorded artifacts", () => {
  it("resolves whitelisted names and rejects everything else", () => {
    expect(resolveRecordedFile("scheduler-regret.svg").type).toContain("svg");
    expect(resolveRecordedFile("scheduler-regret.csv").type).toContain("csv");
    expect(() => resolveRecordedFile("../../build.zig")).toThrow(/Unknown/);
    expect(() => resolveRecordedFile("nope.svg")).toThrow(/Unknown/);
  });
});

describe("decodeP5", () => {
  it("round-trips through encodeP5", () => {
    const pixels = Buffer.from([0, 10, 20, 255, 5, 9]);
    const decoded = decodeP5(encodeP5(3, 2, pixels));
    expect(decoded.width).toBe(3);
    expect(decoded.height).toBe(2);
    expect(Buffer.compare(decoded.pixels, pixels)).toBe(0);
  });

  it("preserves dark leading pixels after the header separator", () => {
    const pixels = Buffer.from([0, 0, 0, 0]);
    expect(Buffer.compare(decodeP5(encodeP5(2, 2, pixels)).pixels, pixels)).toBe(0);
  });

  it("accepts CRLF as the single header separator", () => {
    const pixels = Buffer.from([1, 2, 3, 4]);
    const file = Buffer.concat([Buffer.from("P5\n2 2\n255\r\n", "ascii"), pixels]);
    expect(Buffer.compare(decodeP5(file).pixels, pixels)).toBe(0);
  });

  it("rejects non-P5 magic, wrong maxval, and short rasters", () => {
    expect(() => decodeP5(Buffer.from("P2\n1 1\n255\n0", "ascii"))).toThrow(/unsupported image format/);
    expect(() =>
      decodeP5(Buffer.concat([Buffer.from("P5\n1 1\n65535\n", "ascii"), Buffer.from([0, 0])])),
    ).toThrow(/invalid PGM/);
    expect(() => decodeP5(encodeP5(4, 4, Buffer.alloc(16)).subarray(0, 20))).toThrow(/incomplete image data/);
  });
});

describe("request validation", () => {
  it("compile: defaults, clamping, and limits", () => {
    const parsed = parseCompileRequest({ source: "task t() {}" });
    expect(parsed.example).toBe("Vector addition");
    expect(parsed.size).toBe(1024);
    expect(parseCompileRequest({ source: "x", size: -5 }).size).toBe(1);
    expect(() => parseCompileRequest({})).toThrow(/64 KiB/);
    expect(() => parseCompileRequest({ source: "x".repeat(64 * 1024 + 1) })).toThrow(/64 KiB/);
    expect(parseCompileRequest({ source: "x", inputs: [1, 2] }).inputs).toEqual([]);
  });

  it("image: bounds and raster consistency", () => {
    const pixels = Buffer.alloc(4).toString("base64");
    expect(parseImageRequest({ width: 2, height: 2, pixels_base64: pixels }).pixels.length).toBe(4);
    expect(() => parseImageRequest({ width: 0, height: 2, pixels_base64: pixels })).toThrow(/between 1 and 512/);
    expect(() => parseImageRequest({ width: 3, height: 3, pixels_base64: pixels })).toThrow(/does not match/);
  });
});

describe("buildStages", () => {
  const timings = {
    source: "task t() {}",
    checked: "checked main.hto: 1 task(s), 0 buffer(s), 1 pipeline(s)",
    ast: "Program\n  Task t placement=@auto",
    graph: "Task t",
    output: "Result output: [1]",
    executionInputs: ["a=1,2,3"],
    checkMs: 1.5,
    graphMs: 0.5,
    executionMs: 2.25,
    llvmArtifact: { output: "; ModuleID", status: "produced" as const, elapsed_ms: 3 },
    metalArtifact: { output: "no metal here", status: "unavailable" as const, elapsed_ms: 1 },
  };

  it("emits five stages in pipeline order with real artifacts embedded", () => {
    const stages = buildStages(timings);
    expect(stages.map((stage) => stage.id)).toEqual(["frontend", "graph", "llvm", "metal", "runtime"]);
    expect(stages[0].output).toBe(timings.ast);
    expect(stages[1].output).toBe(timings.graph);
    expect(stages[4].output).toBe(timings.output);
  });

  it("propagates backend failure instead of masking it", () => {
    const metal = buildStages(timings).find((stage) => stage.id === "metal");
    expect(metal?.ok).toBe(false);
    expect(metal?.status).toBe("unavailable");
    expect(metal?.output).toBe("no metal here");
  });
});

describe("runHto process handling", () => {
  it("resolves trimmed stdout from a zero-exit process", async () => {
    await expect(runHto(["hello world"], { binary: "/bin/echo" })).resolves.toBe("hello world");
  });

  it("rejects with stderr when the process exits non-zero", async () => {
    await expect(runHto(["-c", "echo boom >&2; exit 3"], { binary: "/bin/sh" })).rejects.toThrow(/boom/);
  });

  it("rejects when the binary does not exist", async () => {
    await expect(runHto([], { binary: "/nonexistent/hto-binary" })).rejects.toThrow();
  });
});
