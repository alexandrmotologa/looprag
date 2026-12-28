"use client";

import {
  CheckCircle,
  ShieldCheck,
  ShieldWarning,
  WarningCircle,
  XCircle,
} from "@phosphor-icons/react";

import type { TraceRecord } from "@/lib/types";

interface LinearVsCragProps {
  trace: TraceRecord;
}

export function LinearVsCrag({ trace }: LinearVsCragProps) {
  const linear = trace.linear_summary;
  const report = trace.hallucination_report;
  const finalRel = trace.grade_summary.final_relevant ?? 0;

  return (
    <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      {/* Left: Linear Naive RAG */}
      <article className="panel-card flex flex-col overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E5E7EB] bg-[#FCFCFB] px-4 sm:px-5 py-3">
          <div className="flex items-center gap-2 min-w-0">
            <WarningCircle size={18} weight="fill" className="text-[#E11D48] shrink-0" />
            <h3 className="font-[family-name:var(--font-display)] text-[14px] font-semibold text-[#111827] whitespace-nowrap">
              Linear Naive RAG (Single Pass)
            </h3>
          </div>
          <span className="inline-flex items-center rounded-full border border-[#FECDD3] bg-[#FFF1F2] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[#BE123C] tabular-nums whitespace-nowrap shrink-0">
            {linear.relevant_count}/{linear.chunks.length} relevant
          </span>
        </div>

        <div className="flex flex-1 flex-col gap-4 p-4 sm:p-5">
          <div className="rounded-lg border border-[#FECDD3] bg-[#FFF1F2]/70 px-3.5 py-2.5 text-[13px] text-[#881337]">
            <span className="font-semibold">Baseline risk: </span>
            {linear.risk_flag}
          </div>

          <div className="flex-1">
            <p className="mb-1.5 text-[12px] font-medium text-[#6B7280]">
              Blind dense-only answer
            </p>
            <p className="rounded-lg border border-[#E5E7EB] bg-[#FAFAF9] p-3.5 text-[13.5px] leading-relaxed text-[#1F2937]">
              {trace.linear_answer}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-[#E5E7EB] pt-3 font-mono text-[11.5px] text-[#4B5563] tabular-nums">
            <span>Mode: dense_only</span>
            <span>Avg score: {linear.avg_relevance.toFixed(2)}</span>
            <span>Retries: 0</span>
            <span>Hallucination gate: off</span>
          </div>
        </div>
      </article>

      {/* Right: LoopRAG (CRAG State Machine) */}
      <article className="panel-card flex flex-col overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E5E7EB] bg-[#FCFCFB] px-4 sm:px-5 py-3">
          <div className="flex items-center gap-2 min-w-0">
            {trace.final_status === "abstain" ? (
              <ShieldWarning size={18} weight="fill" className="text-[#4F46E5] shrink-0" />
            ) : (
              <ShieldCheck size={18} weight="fill" className="text-[#059669] shrink-0" />
            )}
            <h3 className="font-[family-name:var(--font-display)] text-[14px] font-semibold text-[#111827] whitespace-nowrap">
              LoopRAG (CRAG + Self-RAG)
            </h3>
          </div>
          <span
            className={`inline-flex items-center rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wide whitespace-nowrap shrink-0 ${
              trace.final_status === "verified"
                ? "border-[#A7F3D0] bg-[#ECFDF5] text-[#065F46]"
                : trace.final_status === "revised"
                  ? "border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]"
                  : "border-[#C7D2FE] bg-[#EEF2FF] text-[#3730A3]"
            }`}
          >
            {trace.final_status}
          </span>
        </div>

        <div className="flex flex-1 flex-col gap-4 p-4 sm:p-5">
          {trace.escalate_to_human && (
            <div className="rounded-lg border border-[#C7D2FE] bg-[#EEF2FF] px-3.5 py-2.5 text-[13px] text-[#312E81]">
              <span className="font-semibold">Escalated to human review: </span>
              Allowed retries completed without verified evidence in the corpus.
            </div>
          )}

          {report.stripped_claims.length > 0 && (
            <div className="rounded-lg border border-[#FDE68A] bg-[#FFFBEB] px-3.5 py-2.5 text-[13px] text-[#78350F]">
              <p className="font-semibold mb-1">
                Stripped {report.stripped_claims.length} unverified claim(s) during revise_draft:
              </p>
              <ul className="space-y-1 text-[12.5px]">
                {report.stripped_claims.map((s, idx) => (
                  <li key={idx} className="line-through opacity-85">
                    {s}
                  </li>
                ))}
              </ul>
            </div>
          )}

          <div className="flex-1">
            <p className="mb-1.5 text-[12px] font-medium text-[#6B7280]">
              Verified control-loop output
            </p>
            <p className="rounded-lg border border-[#E5E7EB] bg-[#FFFFFF] p-3.5 text-[13.5px] leading-relaxed text-[#111827]">
              {trace.crag_answer}
            </p>
          </div>

          {report.checked && report.claims.length > 0 && (
            <div className="space-y-2">
              <p className="text-[12px] font-medium text-[#6B7280]">
                Sentence-level grounding report ({report.supported_claims}/{report.total_claims} supported)
              </p>
              <div className="space-y-1.5">
                {report.claims.map((claim, idx) => {
                  const ok = claim.status === "SUPPORTED";
                  return (
                    <div
                      key={idx}
                      className={`rounded-lg border px-3 py-2 text-[12.5px] ${
                        ok
                          ? "border-[#A7F3D0] bg-[#ECFDF5]/60 text-[#064E3B]"
                          : "border-[#FECDD3] bg-[#FFF1F2]/70 text-[#881337]"
                      }`}
                    >
                      <div className="flex items-start gap-2">
                        {ok ? (
                          <CheckCircle size={15} weight="fill" className="mt-0.5 text-[#059669] shrink-0" />
                        ) : (
                          <XCircle size={15} weight="fill" className="mt-0.5 text-[#E11D48] shrink-0" />
                        )}
                        <div className="min-w-0 flex-1 space-y-1">
                          <p className="text-[#111827]">{claim.sentence}</p>
                          <p className="font-mono text-[11px] opacity-90">{claim.reason}</p>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-[#E5E7EB] pt-3 font-mono text-[11.5px] text-[#4B5563] tabular-nums">
            <span>Relevant: {finalRel}</span>
            <span>Passes: {trace.pass_history.length}</span>
            <span>Rewrites: {trace.retry_count}</span>
            <span>Latency: {trace.latency_ms}ms</span>
          </div>
        </div>
      </article>
    </section>
  );
}
