import type { TraceRecord } from "./types";

function escapeCsvCell(value: unknown): string {
  let str = String(value ?? "");
  // Neutralize spreadsheet formula injection (CWE-1236).
  if (/^[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function downloadJson(filename: string, data: unknown): void {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

export function exportTracesCsv(traces: TraceRecord[], filename = "looprag-traces.csv"): void {
  const headers = [
    "trace_id",
    "created_at",
    "final_status",
    "engine_mode",
    "retry_count",
    "revision_count",
    "passes_executed",
    "pass1_relevant",
    "final_relevant",
    "relevance_threshold",
    "max_retries",
    "hallucination_check_enabled",
    "escalate_to_human",
    "latency_ms",
    "original_query",
  ];
  const lines = [headers.join(",")];
  for (const t of traces) {
    lines.push(
      [
        t.trace_id,
        t.created_at,
        t.final_status,
        t.engine_mode,
        t.retry_count,
        t.revision_count,
        t.grade_summary.passes_executed ?? t.pass_history.length,
        t.grade_summary.pass1_relevant ?? 0,
        t.grade_summary.final_relevant ?? 0,
        t.relevance_threshold,
        t.max_retries,
        t.hallucination_check_enabled,
        t.escalate_to_human,
        t.latency_ms,
        t.original_query,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}
