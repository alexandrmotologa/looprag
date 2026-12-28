"use client";

import { useEffect, useState } from "react";
import { ArrowRight, ShieldWarning } from "@phosphor-icons/react";

import type { PassSnapshot } from "@/lib/types";

interface PassDiffTimelineProps {
  passes: PassSnapshot[];
  threshold: number;
}

export function PassDiffTimeline({ passes, threshold }: PassDiffTimelineProps) {
  const [selectedIdx, setSelectedIdx] = useState(0);

  useEffect(() => {
    if (passes.length > 0) {
      setSelectedIdx(passes.length - 1);
    }
  }, [passes.length]);

  if (passes.length === 0) return null;

  const activePass = passes[Math.min(selectedIdx, passes.length - 1)];

  return (
    <section className="panel-card overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E5E7EB] px-4 sm:px-5 py-3">
        <h3 className="font-[family-name:var(--font-display)] text-[15px] font-semibold text-[#111827] whitespace-nowrap">
          Pass-by-Pass Grading & Rewrite Diff
        </h3>
        <div className="flex flex-wrap items-center gap-1.5" role="tablist" aria-label="Execution passes">
          {passes.map((p, idx) => {
            const active = idx === Math.min(selectedIdx, passes.length - 1);
            return (
              <button
                key={p.pass_number}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setSelectedIdx(idx)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-mono text-[11.5px] font-medium tabular-nums transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? "border-[#111827] bg-[#111827] text-white"
                    : "border-[#E5E7EB] bg-[#FFFFFF] text-[#4B5563] hover:bg-[#F3F4F6]"
                }`}
              >
                <span>Pass {p.pass_number}</span>
                <span className="opacity-75">
                  {p.retrieval_mode === "hybrid_rrf" ? "Hybrid RRF" : "Dense"}
                </span>
                <span
                  className={`rounded px-1 py-0.5 text-[10px] ${
                    active
                      ? p.passed_gate
                        ? "bg-[#059669] text-white"
                        : "bg-[#D97706] text-white"
                      : p.passed_gate
                        ? "bg-[#ECFDF5] text-[#065F46]"
                        : "bg-[#FFFBEB] text-[#92400E]"
                  }`}
                >
                  {p.relevant_count}/{p.chunks.length}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="space-y-4 p-4 sm:p-5">
        {activePass.rewrite_applied && (
          <div className="rounded-lg border border-[#FDE68A] bg-[#FFFBEB] p-3.5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-[11.5px] font-semibold text-[#92400E]">
                Query Rewrite #{activePass.rewrite_applied.attempt}: {activePass.rewrite_applied.strategy}
              </span>
              <span className="font-mono text-[11px] text-[#B45309] tabular-nums whitespace-nowrap shrink-0">
                next_mode={activePass.rewrite_applied.next_mode} | top_k={activePass.rewrite_applied.next_top_k}
              </span>
            </div>
            <div className="grid grid-cols-1 gap-2 md:grid-cols-[1fr_auto_1fr] md:items-center text-[12.5px]">
              <div className="rounded border border-[#FDE68A] bg-[#FFFFFF] px-3 py-2 font-mono text-[#4B5563] break-words">
                {activePass.rewrite_applied.before_query}
              </div>
              <ArrowRight size={16} className="hidden md:block text-[#B45309] shrink-0" />
              <div className="rounded border border-[#F59E0B] bg-[#FFFFFF] px-3 py-2 font-mono text-[#111827] break-words">
                {activePass.rewrite_applied.after_query}
              </div>
            </div>
            {activePass.rewrite_applied.added_terms.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[11.5px] text-[#78350F] font-medium">Expanded terms:</span>
                {activePass.rewrite_applied.added_terms.map((term) => (
                  <span
                    key={term}
                    className="rounded border border-[#FCD34D] bg-[#FFFFFF] px-2 py-0.5 font-mono text-[11px] text-[#92400E] whitespace-nowrap shrink-0"
                  >
                    +{term}
                  </span>
                ))}
              </div>
            )}
            <p className="text-[12.5px] text-[#78350F]">{activePass.rewrite_applied.rationale}</p>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11.5px] text-[#4B5563] tabular-nums">
          <span>Relevant: {activePass.relevant_count}</span>
          <span>Weak: {activePass.weak_count}</span>
          <span>Irrelevant: {activePass.irrelevant_count}</span>
          <span>Avg score: {activePass.avg_relevance.toFixed(2)}</span>
          <span>Gate threshold: {threshold.toFixed(2)}</span>
          <span>Duration: {activePass.duration_ms}ms</span>
        </div>

        <div className="space-y-2.5">
          {activePass.chunks.map((ch) => {
            const badgeClass =
              ch.grade === "RELEVANT"
                ? "border-[#A7F3D0] bg-[#ECFDF5] text-[#065F46]"
                : ch.grade === "WEAK"
                  ? "border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]"
                  : "border-[#FECDD3] bg-[#FFF1F2] text-[#BE123C]";

            return (
              <div
                key={`${activePass.pass_number}-${ch.id}`}
                className="rounded-lg border border-[#E5E7EB] bg-[#FFFFFF] p-3.5 space-y-2"
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-[12px] font-semibold text-[#111827] whitespace-nowrap shrink-0">
                        {ch.doc_code}
                      </span>
                      <span className="text-[13.5px] font-medium text-[#1F2937]">
                        {ch.doc_title}
                      </span>
                      {ch.untrusted_injection && (
                        <span className="inline-flex items-center gap-1 rounded-full border border-[#FECDD3] bg-[#FFF1F2] px-2 py-0.5 font-mono text-[10.5px] font-semibold text-[#BE123C] whitespace-nowrap shrink-0">
                          <ShieldWarning size={12} weight="fill" />
                          Prompt injection flagged
                        </span>
                      )}
                    </div>
                    <p className="mt-1 text-[12.5px] leading-relaxed text-[#4B5563]">
                      {ch.content}
                    </p>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    <span className="font-mono text-[13px] font-semibold text-[#111827] tabular-nums whitespace-nowrap shrink-0">
                      {ch.relevance_score.toFixed(2)}
                    </span>
                    <span
                      className={`rounded-full border px-2 py-0.5 font-mono text-[10.5px] font-semibold whitespace-nowrap shrink-0 ${badgeClass}`}
                    >
                      {ch.grade}
                    </span>
                  </div>
                </div>

                {/* Transparent component breakdown */}
                <div className="grid grid-cols-1 gap-2 border-t border-[#F3F4F6] pt-2 sm:grid-cols-3">
                  <ScoreBar label="Dense (0.40)" value={ch.dense_component} color="#4F46E5" />
                  <ScoreBar label="Entity (0.35)" value={ch.entity_component} color="#059669" />
                  <ScoreBar label="Lexical (0.25)" value={ch.lexical_component} color="#D97706" />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] text-[#4B5563]">
                  <span>{ch.reason}</span>
                  {ch.matched_entities.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1">
                      {ch.matched_entities.map((ent) => (
                        <span
                          key={ent}
                          className="rounded border border-[#E5E7EB] bg-[#F9FAFB] px-1.5 py-0.5 font-mono text-[10.5px] text-[#111827] whitespace-nowrap shrink-0"
                        >
                          {ent}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}

function ScoreBar({ label, value, color }: { label: string; value: number; color: string }) {
  const pct = Math.max(0, Math.min(100, Math.round(value * 100)));
  return (
    <div className="flex items-center gap-2 font-mono text-[11px] text-[#4B5563] tabular-nums">
      <span className="w-[92px] shrink-0 whitespace-nowrap">{label}</span>
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[#F3F4F6]">
        <div
          className="h-full rounded-full transition-all duration-300"
          style={{ width: `${pct}%`, backgroundColor: color }}
        />
      </div>
      <span className="w-8 text-right shrink-0">{value.toFixed(2)}</span>
    </div>
  );
}
