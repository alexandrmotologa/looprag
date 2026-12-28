"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowCounterClockwise, Play, SlidersHorizontal, Stop } from "@phosphor-icons/react";

import { CyclicGraphCanvas } from "@/components/CyclicGraphCanvas";
import { LinearVsCrag } from "@/components/LinearVsCrag";
import { PassDiffTimeline } from "@/components/PassDiffTimeline";
import { fetchPresets, runLoopStream } from "@/lib/api";
import type { FinalStatus, PassSnapshot, PresetQuery, TraceRecord } from "@/lib/types";

interface EventLogEntry {
  id: number;
  node: string;
  summary: string;
}

export default function StudioPage() {
  const [presets, setPresets] = useState<PresetQuery[]>([]);
  const [selectedPresetKey, setSelectedPresetKey] = useState<string>("vague_eu_cancel");
  const [query, setQuery] = useState<string>("Can EU clients bail out after day 20?");
  const [threshold, setThreshold] = useState<number>(0.48);
  const [maxRetries, setMaxRetries] = useState<number>(2);
  const [hallucinationCheck, setHallucinationCheck] = useState<boolean>(true);
  const [simulateHallucination, setSimulateHallucination] = useState<boolean>(false);

  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [activeNode, setActiveNode] = useState<string | null>(null);
  const [visitedNodes, setVisitedNodes] = useState<string[]>([]);
  const [livePasses, setLivePasses] = useState<PassSnapshot[]>([]);
  const [finalStatus, setFinalStatus] = useState<FinalStatus | null>(null);
  const [trace, setTrace] = useState<TraceRecord | null>(null);
  const [eventLog, setEventLog] = useState<EventLogEntry[]>([]);

  const abortRef = useRef<AbortController | null>(null);
  const eventSeqRef = useRef(0);

  const appendLog = useCallback((node: string, summary: string) => {
    eventSeqRef.current += 1;
    setEventLog((prev) => [...prev, { id: eventSeqRef.current, node, summary }].slice(-16));
  }, []);

  const executeQuery = useCallback(
    async (opts?: {
      queryText?: string;
      presetKey?: string | null;
      thresh?: number;
      retries?: number;
      hallCheck?: boolean;
      simHall?: boolean;
    }) => {
      if (abortRef.current) {
        abortRef.current.abort();
      }
      const q = (opts?.queryText ?? query).trim();
      if (q.length < 2) {
        setError("Enter a question with at least 2 characters.");
        return;
      }

      const controller = new AbortController();
      abortRef.current = controller;

      setRunning(true);
      setError(null);
      setTrace(null);
      setFinalStatus(null);
      setLivePasses([]);
      setVisitedNodes([]);
      setActiveNode("retrieve");
      setEventLog([]);
      eventSeqRef.current = 0;

      try {
        const result = await runLoopStream(
          {
            query: q,
            relevance_threshold: opts?.thresh ?? threshold,
            max_retries: opts?.retries ?? maxRetries,
            min_relevant: 2,
            top_k: 5,
            hallucination_check_enabled: opts?.hallCheck ?? hallucinationCheck,
            simulate_hallucination: opts?.simHall ?? simulateHallucination,
            preset_key: opts?.presetKey === undefined ? selectedPresetKey : opts.presetKey,
          },
          (ev) => {
            const node = String(ev.data.node ?? ev.event);
            if (ev.event === "node_enter") {
              setActiveNode(node);
              setVisitedNodes((prev) => (prev.includes(node) ? prev : [...prev, node]));
              if (node === "retrieve") {
                appendLog(
                  "retrieve",
                  `Pass ${ev.data.pass_number} (${ev.data.retrieval_mode}): fetched ${ev.data.chunks_fetched} chunks`,
                );
              } else if (node === "generate_answer") {
                appendLog(
                  "generate_answer",
                  `Drafted extractive answer from ${ev.data.evidence_count} relevant chunk(s)`,
                );
              } else if (node === "abstain") {
                setFinalStatus("abstain");
                appendLog("abstain", "Insufficient verified evidence; escalated to human review");
              } else if (node === "verified" || node === "revised") {
                setFinalStatus(node);
                appendLog(node, `Completed with final status: ${node}`);
              }
            } else if (ev.event === "pass_graded") {
              const snap = ev.data.snapshot as PassSnapshot;
              setActiveNode("grade_chunks");
              setVisitedNodes((prev) => (prev.includes("grade_chunks") ? prev : [...prev, "grade_chunks"]));
              setLivePasses((prev) => [...prev, snap]);
              appendLog(
                "grade_chunks",
                `Pass ${snap.pass_number}: ${snap.relevant_count}/${snap.chunks.length} relevant (${snap.passed_gate ? "gate passed" : "below gate"})`,
              );
            } else if (ev.event === "query_rewritten") {
              const rw = ev.data.rewrite as { attempt: number; strategy: string; next_mode: string };
              setActiveNode("rewrite_query");
              setVisitedNodes((prev) => (prev.includes("rewrite_query") ? prev : [...prev, "rewrite_query"]));
              appendLog("rewrite_query", `Retry #${rw.attempt} (${rw.strategy}) -> ${rw.next_mode}`);
            } else if (ev.event === "hallucination_checked") {
              const rep = ev.data.report as { passed: boolean; supported_claims: number; total_claims: number };
              setActiveNode("hallucination_check");
              setVisitedNodes((prev) =>
                prev.includes("hallucination_check") ? prev : [...prev, "hallucination_check"],
              );
              appendLog(
                "hallucination_check",
                `Grounding check: ${rep.supported_claims}/${rep.total_claims} supported (${rep.passed ? "pass" : "drift caught"})`,
              );
            } else if (ev.event === "draft_revised") {
              const stripped = (ev.data.stripped_claims as string[]) ?? [];
              setActiveNode("revise_draft");
              setVisitedNodes((prev) => (prev.includes("revise_draft") ? prev : [...prev, "revise_draft"]));
              appendLog("revise_draft", `Stripped ${stripped.length} unverified claim(s) and re-checking`);
            }
          },
          controller.signal,
        );
        setTrace(result);
        setLivePasses(result.pass_history);
        setVisitedNodes(result.node_sequence);
        setFinalStatus(result.final_status);
        setActiveNode(null);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          appendLog("cancelled", "Stream cancelled by user.");
          return;
        }
        setError(err instanceof Error ? err.message : "Failed to run control loop.");
        setActiveNode(null);
      } finally {
        setRunning(false);
        abortRef.current = null;
      }
    },
    [
      appendLog,
      hallucinationCheck,
      maxRetries,
      query,
      selectedPresetKey,
      simulateHallucination,
      threshold,
    ],
  );

  useEffect(() => {
    let active = true;
    fetchPresets()
      .then((items) => {
        if (!active) return;
        setPresets(items);
        if (items.length > 0) {
          const first = items[0];
          setSelectedPresetKey(first.key);
          setQuery(first.query);
          setThreshold(first.recommended_threshold);
          setMaxRetries(first.recommended_max_retries);
          setSimulateHallucination(first.simulate_hallucination);
        }
      })
      .catch(() => {
        // Leave default query ready for manual execution.
      });
    return () => {
      active = false;
    };
  }, []);

  const handleSelectPreset = (preset: PresetQuery) => {
    setSelectedPresetKey(preset.key);
    setQuery(preset.query);
    setThreshold(preset.recommended_threshold);
    setMaxRetries(preset.recommended_max_retries);
    setSimulateHallucination(preset.simulate_hallucination);
    setError(null);
    void executeQuery({
      queryText: preset.query,
      presetKey: preset.key,
      thresh: preset.recommended_threshold,
      retries: preset.recommended_max_retries,
      hallCheck: true,
      simHall: preset.simulate_hallucination,
    });
  };

  const activePreset = presets.find((p) => p.key === selectedPresetKey);

  return (
    <div className="space-y-5">
      <div className="flex flex-col gap-1">
        <h1 className="font-[family-name:var(--font-display)] text-[clamp(1.5rem,2.4vw,2rem)] font-bold tracking-tight text-[#111827] leading-tight">
          Corrective RAG Control Loop
        </h1>
        <p className="max-w-[70ch] text-[14px] text-[#4B5563]">
          Inspect live LangGraph retry cycles, query rewrites, hybrid RRF recovery, and verbatim-number grounding side by side against a blind single-pass baseline.
        </p>
      </div>

      {/* Controls & Preset Runner */}
      <section className="panel-card p-4 sm:p-5 space-y-4">
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Diagnostic preset queries">
          {presets.map((preset) => {
            const active = preset.key === selectedPresetKey;
            return (
              <button
                key={preset.key}
                type="button"
                disabled={running}
                onClick={() => handleSelectPreset(preset)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[12.5px] font-medium transition-colors whitespace-nowrap shrink-0 disabled:opacity-60 ${
                  active
                    ? "border-[#111827] bg-[#111827] text-white"
                    : "border-[#E5E7EB] bg-[#FFFFFF] text-[#374151] hover:bg-[#F3F4F6] hover:text-[#111827]"
                }`}
              >
                <span>{preset.label}</span>
              </button>
            );
          })}
        </div>

        {activePreset && (
          <p className="text-[12.5px] text-[#4B5563]">{activePreset.description}</p>
        )}

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void executeQuery();
          }}
          className="flex flex-col gap-3 sm:flex-row sm:items-stretch"
        >
          <label htmlFor="query-input" className="sr-only">
            Question to evaluate
          </label>
          <input
            id="query-input"
            type="text"
            maxLength={500}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelectedPresetKey("");
            }}
            placeholder="Ask a vague policy question, exact code (ERR-402), or unanswerable trap..."
            className="flex-1 rounded-lg border border-[#D1D5DB] bg-[#FFFFFF] px-3.5 py-2.5 text-[14px] text-[#111827] placeholder:text-[#6B7280] focus:border-[#4F46E5] focus:outline-none"
          />
          <div className="flex items-center gap-2 shrink-0">
            {running ? (
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#FECDD3] bg-[#FFF1F2] px-4 py-2.5 text-[13.5px] font-semibold text-[#BE123C] hover:bg-[#FFE4E6] transition-colors whitespace-nowrap shrink-0"
              >
                <Stop size={15} weight="fill" />
                <span>Stop Stream</span>
              </button>
            ) : (
              <button
                type="submit"
                className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-[#111827] px-4 py-2.5 text-[13.5px] font-semibold text-white hover:bg-[#1F2937] active:translate-y-px transition-all whitespace-nowrap shrink-0"
              >
                <Play size={15} weight="fill" />
                <span>Run Loop</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                setTrace(null);
                setLivePasses([]);
                setVisitedNodes([]);
                setFinalStatus(null);
                setEventLog([]);
                setError(null);
              }}
              aria-label="Reset diagram"
              title="Reset diagram"
              className="inline-flex h-[42px] w-[42px] items-center justify-center rounded-lg border border-[#E5E7EB] bg-[#FFFFFF] text-[#4B5563] hover:bg-[#F3F4F6] hover:text-[#111827] transition-colors shrink-0"
            >
              <ArrowCounterClockwise size={16} />
            </button>
          </div>
        </form>

        {/* Tunable control-loop parameters */}
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3 border-t border-[#E5E7EB] pt-3.5 text-[12.5px] text-[#374151]">
          <span className="inline-flex items-center gap-1.5 font-medium text-[#111827] whitespace-nowrap shrink-0">
            <SlidersHorizontal size={15} />
            Loop Controls
          </span>

          <label className="flex items-center gap-2.5 whitespace-nowrap">
            <span>Threshold</span>
            <input
              type="range"
              min={0.2}
              max={0.85}
              step={0.02}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-24 accent-[#4F46E5]"
            />
            <span className="w-9 font-mono text-[12px] font-semibold text-[#111827] tabular-nums">
              {threshold.toFixed(2)}
            </span>
          </label>

          <label className="flex items-center gap-2.5 whitespace-nowrap">
            <span>Max retries</span>
            <input
              type="range"
              min={0}
              max={3}
              step={1}
              value={maxRetries}
              onChange={(e) => setMaxRetries(Number(e.target.value))}
              className="w-20 accent-[#D97706]"
            />
            <span className="w-4 font-mono text-[12px] font-semibold text-[#111827] tabular-nums">
              {maxRetries}
            </span>
          </label>

          <label className="inline-flex items-center gap-2 cursor-pointer whitespace-nowrap">
            <input
              type="checkbox"
              checked={hallucinationCheck}
              onChange={(e) => setHallucinationCheck(e.target.checked)}
              className="h-4 w-4 rounded accent-[#059669]"
            />
            <span>Hallucination check</span>
          </label>

          <label className="inline-flex items-center gap-2 cursor-pointer whitespace-nowrap">
            <input
              type="checkbox"
              checked={simulateHallucination}
              onChange={(e) => setSimulateHallucination(e.target.checked)}
              className="h-4 w-4 rounded accent-[#E11D48]"
            />
            <span>Simulate numeric drift</span>
          </label>
        </div>

        {error && (
          <div
            role="alert"
            className="rounded-lg border border-[#FECDD3] bg-[#FFF1F2] px-3.5 py-2.5 text-[13px] text-[#BE123C]"
          >
            {error}
          </div>
        )}
      </section>

      {/* Centerpiece Cyclic Graph */}
      <CyclicGraphCanvas
        activeNode={activeNode}
        visitedNodes={visitedNodes}
        passHistory={livePasses}
        finalStatus={finalStatus}
        maxRetries={maxRetries}
        running={running}
        hallucinationCheckEnabled={hallucinationCheck}
      />

      {/* Live SSE Transition Log */}
      {eventLog.length > 0 && (
        <section className="panel-card px-4 sm:px-5 py-3.5" aria-live="polite">
          <div className="mb-2 flex items-center justify-between gap-2">
            <h2 className="font-[family-name:var(--font-display)] text-[13px] font-semibold text-[#111827]">
              SSE State Transitions
            </h2>
            <span className="font-mono text-[11px] text-[#6B7280] tabular-nums whitespace-nowrap shrink-0">
              {eventLog.length} events
            </span>
          </div>
          <ol className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 lg:grid-cols-3">
            {eventLog.map((entry) => (
              <li
                key={entry.id}
                className="flex items-start gap-2 rounded-md border border-[#E5E7EB] bg-[#FAFAF9] px-2.5 py-1.5 font-mono text-[11px] text-[#374151]"
              >
                <span className="font-semibold text-[#111827] whitespace-nowrap shrink-0">
                  {entry.node}
                </span>
                <span className="min-w-0 break-words text-[#4B5563]">{entry.summary}</span>
              </li>
            ))}
          </ol>
        </section>
      )}

      {/* Side-by-Side Comparison */}
      {trace && <LinearVsCrag trace={trace} />}

      {/* Pass-by-Pass Diff Inspector */}
      {livePasses.length > 0 && <PassDiffTimeline passes={livePasses} threshold={threshold} />}

      {!trace && !running && livePasses.length === 0 && (
        <section className="panel-card px-5 py-8 text-center">
          <p className="font-[family-name:var(--font-display)] text-[15px] font-semibold text-[#111827]">
            Pick a preset scenario or submit a custom query
          </p>
          <p className="mx-auto mt-1 max-w-[56ch] text-[13px] text-[#4B5563]">
            Watch Pass 1 run dense-only vector search, trigger query rewriting into Hybrid RRF when chunks fail grading, catch unverified numbers, or abstain when evidence is absent.
          </p>
        </section>
      )}
    </div>
  );
}
