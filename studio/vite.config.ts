import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import {
  buildStages,
  captureHto,
  decodeP5,
  docRegistry,
  encodeP5,
  executionArguments,
  parseCompileRequest,
  parseImageRequest,
  projectRoot,
  readExamples,
  readJson,
  recordedDataset,
  recordedFiles,
  resolveDoc,
  resolveRecordedFile,
  runHto,
} from "./server/hto";

function json(response: import("node:http").ServerResponse, status: number, body: unknown) {
  response.statusCode = status;
  response.setHeader("Content-Type", "application/json; charset=utf-8");
  response.end(JSON.stringify(body));
}

function htoApi(): Plugin {
  return {
    name: "hto-local-compiler-api",
    configureServer(server) {
      // Real example sources, read from the repository on every request.
      server.middlewares.use("/api/examples", async (_request, response) => {
        try {
          json(response, 200, { ok: true, examples: await readExamples() });
        } catch (error) {
          json(response, 500, { ok: false, error: error instanceof Error ? error.message : "Failed to read examples." });
        }
      });

      // Canonical markdown documentation.
      server.middlewares.use("/api/doc", async (request, response) => {
        try {
          const slug = new URL(request.url ?? "", "http://localhost").searchParams.get("slug") ?? "";
          const resolved = resolveDoc(slug);
          json(response, 200, { ok: true, title: resolved.title, markdown: await readFile(resolved.file, "utf8") });
        } catch {
          json(response, 404, { ok: false, error: "Unknown document." });
        }
      });
      server.middlewares.use("/api/docs", (_request, response) => {
        json(response, 200, { ok: true, docs: docRegistry.map(({ slug, title }) => ({ slug, title })) });
      });

      // Recorded dataset artifacts (SVG plots, raw CSV, checksums).
      server.middlewares.use("/api/recorded", async (request, response) => {
        const name = new URL(request.url ?? "", "http://localhost").searchParams.get("file");
        if (!name) {
          json(response, 200, { ok: true, dataset: recordedDataset, files: Object.keys(recordedFiles) });
          return;
        }
        try {
          const { absolute, type } = resolveRecordedFile(name);
          const contents = await readFile(absolute);
          response.statusCode = 200;
          response.setHeader("Content-Type", type);
          response.end(contents);
        } catch {
          json(response, 404, { ok: false, error: "Unknown recorded artifact." });
        }
      });

      // Compile + inspect + execute one program through the real binary.
      server.middlewares.use("/api/compile-run", async (request, response) => {
        if (request.method !== "POST") {
          json(response, 405, { ok: false, error: "Use POST for compiler requests." });
          return;
        }
        let directory: string | undefined;
        try {
          const body = parseCompileRequest(await readJson(request));
          directory = await mkdtemp(resolve(tmpdir(), "hto-studio-"));
          const sourcePath = resolve(directory, "main.hto");
          await writeFile(sourcePath, body.source, "utf8");

          const started = performance.now();
          const checkStarted = performance.now();
          const checked = await runHto(["check", sourcePath]);
          const ast = await runHto(["inspect-ast", sourcePath]);
          const checkMs = performance.now() - checkStarted;
          const graphStarted = performance.now();
          const graph = await runHto(["inspect", sourcePath]);
          const graphMs = performance.now() - graphStarted;
          const llvmArtifact = await captureHto(["emit-llvm", sourcePath]);
          const metalArtifact = await captureHto(["emit-metal", sourcePath]);
          const generated = executionArguments(body.example, body.size);
          const executionInputs = body.inputs.length > 0 ? body.inputs : generated.args;
          const executionStarted = performance.now();
          const output = await runHto(["run", sourcePath, ...executionInputs]);
          const executionMs = performance.now() - executionStarted;

          json(response, 200, {
            ok: true,
            checked,
            ast,
            graph,
            output,
            elapsed_ms: Number((performance.now() - started).toFixed(3)),
            actual_elements: generated.actualSize,
            backend: "HTO CPU reference",
            inputs: executionInputs,
            stages: buildStages({
              source: body.source,
              checked,
              ast,
              graph,
              output,
              executionInputs,
              checkMs,
              graphMs,
              executionMs,
              llvmArtifact,
              metalArtifact,
            }),
          });
        } catch (error) {
          json(response, 400, { ok: false, error: error instanceof Error ? error.message : "Unknown compiler error." });
        } finally {
          if (directory) await rm(directory, { recursive: true, force: true });
        }
      });

      // Image lab: real demo-pgm execution with autonomous placement.
      server.middlewares.use("/api/image-blur", async (request, response) => {
        if (request.method !== "POST") {
          json(response, 405, { ok: false, error: "Use POST for image requests." });
          return;
        }
        let directory: string | undefined;
        try {
          const image = parseImageRequest(await readJson(request));
          directory = await mkdtemp(resolve(tmpdir(), "hto-image-"));
          const inputPath = resolve(directory, "input.pgm");
          const outputPath = resolve(directory, "output.pgm");
          await writeFile(inputPath, encodeP5(image.width, image.height, image.pixels));
          const sourcePath = resolve(projectRoot, "examples/image_blur.hto");
          const graph = await runHto(["inspect", sourcePath]);
          const started = performance.now();
          const cli = await runHto(["demo-pgm", sourcePath, inputPath, outputPath, "--backend=auto"], {
            timeoutMs: 30_000,
          });
          const decoded = decodeP5(await readFile(outputPath));
          const selected = cli.match(/backend:\s*([^\n]+)/)?.[1]?.trim() ?? "auto";
          json(response, 200, {
            ok: true,
            width: decoded.width,
            height: decoded.height,
            pixels_base64: decoded.pixels.toString("base64"),
            selected_device: selected,
            end_to_end_ns: Number(cli.match(/end-to-end:\s*(\d+)\s*ns/)?.[1] ?? 0),
            api_elapsed_ms: Number((performance.now() - started).toFixed(3)),
            graph,
            cli_output: cli,
          });
        } catch (error) {
          json(response, 400, {
            ok: false,
            error: error instanceof Error ? error.message : "Unknown image execution error.",
          });
        } finally {
          if (directory) await rm(directory, { recursive: true, force: true });
        }
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), htoApi()],
  server: { host: "127.0.0.1", port: 5173 },
});
