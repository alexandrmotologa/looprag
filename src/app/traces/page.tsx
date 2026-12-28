"use client";

import { useCallback, useEffect, useState } from "react";
import { DownloadSimple, Trash } from "@phosphor-icons/react";

import { LinearVsCrag } from "@/components/LinearVsCrag";
import { PassDiffTimeline } from "@/components/PassDiffTimeline";
import { deleteTrace, fetchTraces } from "@/lib/api";
import { downloadJson, exportTracesCsv } from "@/lib/export";
import type { FinalStatus, TraceRecord } from "@/lib/types";

type StatusFilter = "all" | FinalStatus;

export default function TracesPage() {
  const [traces, setTraces] = useState<TraceRecord[]>([]);
  const [filter, setFilter] = useState<StatusFilter>("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadTraces = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const items = await fetchTraces(50);
      setTraces(items);
      if (items.length > 0 && !selectedId) {
        setSelectedId(items[0].trace_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load execution traces.");
    } finally {
      setLoading(false);
    }
  }, [selectedId]);

  useEffect(() => {
    void loadTraces();
  }, [loadTraces]);

  const filtered = filter === "all" ? traces : traces.filter((t) => t.final_status === filter);
  const activeTrace =
    filtered.find((t) => t.trace_id === selectedId) ?? filtered[0] ?? null;

  const handleDelete = async (traceId: string) => {
    try {
      await deleteTrace(traceId);
      setTraces((prev) => prev.filter((t) => t.trace_id !== traceId));
      if (selectedId === traceId) setSelectedId(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete trace.");
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="font-[family-name:var(--font-display)] text-[clamp(1.5rem,2.4vw,2rem)] font-bold tracking-tight text-[#111827]">
            Execution Traces
          </h1>
          <p className="text-[14px] text-[#4B5563]">
            Review persisted CRAG runs pass by pass, inspect query rewrites, or export results to CSV and JSON.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={filtered.length === 0}
            onClick={() => exportTracesCsv(filtered)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E7EB] bg-[#FFFFFF] px-3 py-2 text-[12.5px] font-medium text-[#111827] hover:bg-[#F3F4F6] disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            <DownloadSimple size={15} />
            <span>Export CSV</span>
          </button>
          <button
            type="button"
            disabled={filtered.length === 0}
            onClick={() => downloadJson("looprag-traces.json", filtered)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E7EB] bg-[#FFFFFF] px-3 py-2 text-[12.5px] font-medium text-[#111827] hover:bg-[#F3F4F6] disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            <DownloadSimple size={15} />
            <span>Export JSON</span>
          </button>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter traces by outcome">
        {(["all", "verified", "revised", "abstain"] as StatusFilter[]).map((status) => {
          const active = filter === status;
          const count =
            status === "all"
              ? traces.length
              : traces.filter((t) => t.final_status === status).length;
          return (
            <button
              key={status}
              type="button"
              onClick={() => setFilter(status)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[12.5px] font-medium capitalize whitespace-nowrap shrink-0 ${
                active
                  ? "border-[#111827] bg-[#111827] text-white"
                  : "border-[#E5E7EB] bg-[#FFFFFF] text-[#4B5563] hover:bg-[#F3F4F6]"
              }`}
            >
              <span>{status}</span>
              <span className="font-mono text-[11px] tabular-nums opacity-80">{count}</span>
            </button>
          );
        })}
      </div>

      {error && (
        <div role="alert" className="rounded-lg border border-[#FECDD3] bg-[#FFF1F2] px-4 py-2.5 text-[13px] text-[#BE123C]">
          {error}
        </div>
      )}

      {loading ? (
        <div className="panel-card p-8 text-center text-[13.5px] text-[#6B7280]">
          Loading execution traces...
        </div>
      ) : filtered.length === 0 ? (
        <div className="panel-card p-8 text-center">
          <p className="font-[family-name:var(--font-display)] text-[15px] font-semibold text-[#111827]">
            No matching traces yet
          </p>
          <p className="mt-1 text-[13px] text-[#4B5563]">
            Run a preset or custom query in the Studio to record pass-by-pass execution history.
          </p>
        </div>
      ) : (
        <div className="space-y-5">
          <section className="panel-card overflow-x-auto">
            <table className="w-full min-w-[680px] text-left text-[13px]">
              <thead className="border-b border-[#E5E7EB] bg-[#FCFCFB] text-[11.5px] font-semibold uppercase tracking-wide text-[#6B7280]">
                <tr>
                  <th className="px-4 py-2.5">Query</th>
                  <th className="px-3 py-2.5">Status</th>
                  <th className="px-3 py-2.5">Passes</th>
                  <th className="px-3 py-2.5">Rewrites</th>
                  <th className="px-3 py-2.5">Latency</th>
                  <th className="px-4 py-2.5 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F3F4F6]">
                {filtered.map((item) => {
                  const selected = activeTrace?.trace_id === item.trace_id;
                  return (
                    <tr
                      key={item.trace_id}
                      onClick={() => setSelectedId(item.trace_id)}
                      className={`cursor-pointer transition-colors ${
                        selected ? "bg-[#EEF2FF]/60" : "hover:bg-[#FAFAF9]"
                      }`}
                    >
                      <td className="px-4 py-3 font-medium text-[#111827] max-w-[380px] truncate">
                        {item.original_query}
                      </td>
                      <td className="px-3 py-3">
                        <span
                          className={`inline-flex rounded-full border px-2 py-0.5 font-mono text-[10.5px] font-semibold uppercase whitespace-nowrap shrink-0 ${
                            item.final_status === "verified"
                              ? "border-[#A7F3D0] bg-[#ECFDF5] text-[#065F46]"
                              : item.final_status === "revised"
                                ? "border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]"
                                : "border-[#C7D2FE] bg-[#EEF2FF] text-[#3730A3]"
                          }`}
                        >
                          {item.final_status}
                        </span>
                      </td>
                      <td className="px-3 py-3 font-mono text-[12px] text-[#374151] tabular-nums">
                        {item.pass_history.length}
                      </td>
                      <td className="px-3 py-3 font-mono text-[12px] text-[#374151] tabular-nums">
                        {item.retry_count}
                      </td>
                      <td className="px-3 py-3 font-mono text-[12px] text-[#4B5563] tabular-nums">
                        {item.latency_ms}ms
                      </td>
                      <td className="px-4 py-3 text-right">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleDelete(item.trace_id);
                          }}
                          aria-label={`Delete trace ${item.trace_id}`}
                          className="inline-flex items-center justify-center rounded-md border border-[#E5E7EB] p-1.5 text-[#6B7280] hover:border-[#FECDD3] hover:bg-[#FFF1F2] hover:text-[#BE123C] transition-colors shrink-0"
                        >
                          <Trash size={14} />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </section>

          {activeTrace && (
            <div className="space-y-5">
              <LinearVsCrag trace={activeTrace} />
              <PassDiffTimeline
                passes={activeTrace.pass_history}
                threshold={activeTrace.relevance_threshold}
              />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
