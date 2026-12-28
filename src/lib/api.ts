import type {
  DocumentCreateResponse,
  DocumentSummary,
  HealthResponse,
  PresetQuery,
  RunPayload,
  StreamEvent,
  TraceRecord,
} from "./types";

const WS_STORAGE_KEY = "looprag_workspace_id";

export function getWorkspaceId(): string {
  if (typeof window === "undefined") return "ws_looprag_default";
  const existing = window.localStorage.getItem(WS_STORAGE_KEY);
  if (existing && /^[a-z0-9][a-z0-9_-]{3,63}$/.test(existing)) {
    return existing;
  }
  const random =
    typeof crypto !== "undefined" && "randomUUID" in crypto
      ? crypto.randomUUID().replace(/-/g, "").slice(0, 12)
      : Math.random().toString(36).slice(2, 14);
  const created = `ws_${random}`;
  window.localStorage.setItem(WS_STORAGE_KEY, created);
  return created;
}

function buildHeaders(extra?: Record<string, string>): Record<string, string> {
  return {
    "x-looprag-workspace-id": getWorkspaceId(),
    ...extra,
  };
}

async function parseErrorMessage(resp: Response): Promise<string> {
  try {
    const json = (await resp.json()) as { detail?: string };
    if (json.detail) return json.detail;
  } catch {
    // Fall back to status text.
  }
  return `Request failed (${resp.status}).`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch("/api/health", {
    headers: buildHeaders(),
    cache: "no-store",
  });
  if (!resp.ok) throw new Error(await parseErrorMessage(resp));
  return (await resp.json()) as HealthResponse;
}

export async function fetchPresets(): Promise<PresetQuery[]> {
  const resp = await fetch("/api/presets", {
    headers: buildHeaders(),
    cache: "no-store",
  });
  if (!resp.ok) throw new Error(await parseErrorMessage(resp));
  return (await resp.json()) as PresetQuery[];
}

export async function runLoopStream(
  payload: RunPayload,
  onEvent: (ev: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<TraceRecord> {
  const resp = await fetch("/api/run/stream", {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
    signal,
  });
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp));
  }
  if (!resp.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalTrace: TraceRecord | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const rawBlock = buffer.slice(0, boundary).trim();
      buffer = buffer.slice(boundary + 2);
      boundary = buffer.indexOf("\n\n");
      if (!rawBlock) continue;

      let eventName = "message";
      let dataStr = "";
      for (const line of rawBlock.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataStr += line.slice(5).trim();
        }
      }
      if (!dataStr) continue;
      const data = JSON.parse(dataStr) as Record<string, unknown>;
      onEvent({ event: eventName, data });

      if (eventName === "error") {
        throw new Error(String(data.message ?? "Pipeline execution failed."));
      }
      if (eventName === "done" && data.trace) {
        finalTrace = data.trace as TraceRecord;
      }
    }
  }

  if (!finalTrace) {
    throw new Error("Stream ended before receiving the final trace.");
  }
  return finalTrace;
}

export async function fetchTraces(limit = 40): Promise<TraceRecord[]> {
  const resp = await fetch(`/api/traces?limit=${limit}`, {
    headers: buildHeaders(),
    cache: "no-store",
  });
  if (!resp.ok) throw new Error(await parseErrorMessage(resp));
  return (await resp.json()) as TraceRecord[];
}

export async function deleteTrace(traceId: string): Promise<void> {
  const resp = await fetch(`/api/traces/${encodeURIComponent(traceId)}`, {
    method: "DELETE",
    headers: buildHeaders(),
  });
  if (!resp.ok) throw new Error(await parseErrorMessage(resp));
}

export async function fetchCorpus(): Promise<DocumentSummary[]> {
  const resp = await fetch("/api/corpus", {
    headers: buildHeaders(),
    cache: "no-store",
  });
  if (!resp.ok) throw new Error(await parseErrorMessage(resp));
  return (await resp.json()) as DocumentSummary[];
}

export async function createDocument(input: {
  doc_code: string;
  title: string;
  category: string;
  content: string;
}): Promise<DocumentCreateResponse> {
  const resp = await fetch("/api/corpus", {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(input),
  });
  if (!resp.ok) throw new Error(await parseErrorMessage(resp));
  return (await resp.json()) as DocumentCreateResponse;
}

export async function deleteDocument(docId: string): Promise<void> {
  const resp = await fetch(`/api/corpus/${encodeURIComponent(docId)}`, {
    method: "DELETE",
    headers: buildHeaders(),
  });
  if (!resp.ok) throw new Error(await parseErrorMessage(resp));
}
