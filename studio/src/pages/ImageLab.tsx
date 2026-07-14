import { useEffect, useRef, useState } from "react";
import { api, type ImageResult } from "../api";

const MAX_SIDE = 512;

/**
 * Image lab: the upload is decoded to a grayscale matrix in the browser, then
 * executed through the real `hto demo-pgm` pipeline with autonomous CPU/Metal
 * placement. The device shown is the one the runtime actually selected.
 */
export function ImageLab() {
  const [gray, setGray] = useState<{ width: number; height: number; pixels: Uint8Array } | null>(null);
  const [result, setResult] = useState<ImageResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const beforeRef = useRef<HTMLCanvasElement>(null);
  const afterRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (gray && beforeRef.current) paint(beforeRef.current, gray.width, gray.height, gray.pixels);
  }, [gray]);
  useEffect(() => {
    if (result && afterRef.current) {
      const bytes = Uint8Array.from(atob(result.pixels_base64), (char) => char.charCodeAt(0));
      paint(afterRef.current, result.width, result.height, bytes);
    }
  }, [result]);

  async function onFile(file: File) {
    setError(null);
    setResult(null);
    try {
      const bitmap = await createImageBitmap(file);
      const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
      const width = Math.max(1, Math.round(bitmap.width * scale));
      const height = Math.max(1, Math.round(bitmap.height * scale));
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext("2d")!;
      context.drawImage(bitmap, 0, 0, width, height);
      const { data } = context.getImageData(0, 0, width, height);
      const pixels = new Uint8Array(width * height);
      for (let index = 0; index < pixels.length; index++) {
        const offset = index * 4;
        // ITU-R BT.601 luma.
        pixels[index] = Math.round(
          0.299 * data[offset] + 0.587 * data[offset + 1] + 0.114 * data[offset + 2],
        );
      }
      setGray({ width, height, pixels });
    } catch {
      setError("Could not decode that file as an image.");
    }
  }

  async function run() {
    if (!gray) return;
    setRunning(true);
    setError(null);
    try {
      let binary = "";
      gray.pixels.forEach((byte) => (binary += String.fromCharCode(byte)));
      setResult(
        await api.imageBlur({ width: gray.width, height: gray.height, pixels_base64: btoa(binary) }),
      );
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Execution failed.");
    } finally {
      setRunning(false);
    }
  }

  const gpu = result?.selected_device.includes("gpu") ?? false;

  return (
    <>
      <p className="kicker">REAL PIPELINE · AUTONOMOUS PLACEMENT</p>
      <h1>Blur an image through the compiler.</h1>
      <p className="dim" style={{ maxWidth: "46rem" }}>
        Your image becomes a plain <code>matrix&lt;f32&gt;</code>, runs through{" "}
        <code>examples/image_blur.hto</code> via <code>hto demo-pgm --backend=auto</code>, and the runtime decides —
        CPU or Metal. The device below is what it actually chose, read from the CLI output.
      </p>

      <div className="image-grid" style={{ marginTop: "1rem" }}>
        <section className="panel" aria-label="Input image">
          <div className="panel-head">
            <span>Input (grayscale)</span>
            <span>{gray ? `${gray.width}×${gray.height}` : "none"}</span>
          </div>
          <div className="panel-body">
            {gray ? (
              <canvas ref={beforeRef} />
            ) : (
              <button className="dropzone" style={{ width: "100%" }} onClick={() => inputRef.current?.click()}>
                Choose a PNG / JPEG / WebP — it is downscaled to at most {MAX_SIDE}×{MAX_SIDE} and converted to
                grayscale locally.
              </button>
            )}
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(event) => event.target.files?.[0] && onFile(event.target.files[0])}
            />
            <div style={{ display: "flex", gap: "0.5rem", marginTop: "0.75rem" }}>
              <button className="btn" onClick={() => inputRef.current?.click()}>
                {gray ? "Replace image" : "Choose image"}
              </button>
              <button className="btn primary" disabled={!gray || running} onClick={run}>
                {running ? "Executing…" : "▶ Run blur"}
              </button>
            </div>
            {error && (
              <div className="error-box" role="alert" style={{ marginTop: "0.75rem" }}>
                {error}
              </div>
            )}
          </div>
        </section>

        <section className="panel" aria-label="Output image">
          <div className="panel-head">
            <span>Output</span>
            {result ? (
              <span className={`tag ${gpu ? "ok" : "cpu"}`}>{result.selected_device}</span>
            ) : (
              <span>waiting</span>
            )}
          </div>
          <div className="panel-body">
            {result ? (
              <>
                <canvas ref={afterRef} />
                <div
                  style={{ display: "flex", gap: "1.5rem", marginTop: "0.75rem", flexWrap: "wrap" }}
                  aria-label="Measured evidence"
                >
                  <div className="stat">
                    <span>Selected device</span>
                    <strong>{result.selected_device}</strong>
                  </div>
                  <div className="stat">
                    <span>End to end</span>
                    <strong>{(result.end_to_end_ns / 1e6).toFixed(2)} ms</strong>
                  </div>
                  <div className="stat">
                    <span>Bridge round-trip</span>
                    <strong>{result.api_elapsed_ms.toFixed(1)} ms</strong>
                  </div>
                </div>
              </>
            ) : (
              <p className="dim">The blurred result appears here, straight from the PGM the compiler wrote.</p>
            )}
          </div>
        </section>
      </div>

      {result && (
        <section className="panel" style={{ marginTop: "1rem" }} aria-label="CLI evidence">
          <div className="panel-head">
            <span>CLI evidence — verbatim</span>
            <span>hto demo-pgm</span>
          </div>
          <div className="panel-body artifact">
            <pre tabIndex={0}>{result.cli_output}</pre>
            <details>
              <summary className="faint">Graph IR of the blur pipeline</summary>
              <pre tabIndex={0}>{result.graph}</pre>
            </details>
          </div>
        </section>
      )}
    </>
  );
}

function paint(canvas: HTMLCanvasElement, width: number, height: number, pixels: Uint8Array) {
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d")!;
  const image = context.createImageData(width, height);
  for (let index = 0; index < pixels.length; index++) {
    const offset = index * 4;
    image.data[offset] = pixels[index];
    image.data[offset + 1] = pixels[index];
    image.data[offset + 2] = pixels[index];
    image.data[offset + 3] = 255;
  }
  context.putImageData(image, 0, 0);
}
