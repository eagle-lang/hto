/** Typed client for the local compiler bridge. */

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

export type RunResult = {
  ok: true;
  checked: string;
  ast: string;
  graph: string;
  output: string;
  elapsed_ms: number;
  actual_elements: number;
  backend: string;
  inputs: string[];
  stages: Stage[];
};

export type ImageResult = {
  ok: true;
  width: number;
  height: number;
  pixels_base64: string;
  selected_device: string;
  end_to_end_ns: number;
  api_elapsed_ms: number;
  graph: string;
  cli_output: string;
};

type Failure = { ok: false; error: string };

async function post<T>(url: string, body: unknown): Promise<T> {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = (await response.json()) as T | Failure;
  if (!response.ok || !(payload as { ok: boolean }).ok)
    throw new Error((payload as Failure).error ?? "Request failed.");
  return payload as T;
}

async function get<T>(url: string): Promise<T> {
  const response = await fetch(url);
  const payload = (await response.json()) as T | Failure;
  if (!response.ok || !(payload as { ok: boolean }).ok)
    throw new Error((payload as Failure).error ?? "Request failed.");
  return payload as T;
}

export const api = {
  compileRun: (body: { source: string; example: string; size: number; inputs: string[] }) =>
    post<RunResult>("/api/compile-run", body),
  imageBlur: (body: { width: number; height: number; pixels_base64: string }) =>
    post<ImageResult>("/api/image-blur", body),
  examples: () => get<{ ok: true; examples: Record<string, string> }>("/api/examples"),
  docs: () => get<{ ok: true; docs: { slug: string; title: string }[] }>("/api/docs"),
  doc: (slug: string) => get<{ ok: true; title: string; markdown: string }>(`/api/doc?slug=${encodeURIComponent(slug)}`),
};
