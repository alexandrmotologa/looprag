"use client";

import type { FinalStatus, PassSnapshot } from "@/lib/types";

interface CyclicGraphCanvasProps {
  activeNode: string | null;
  visitedNodes: string[];
  passHistory: PassSnapshot[];
  finalStatus: FinalStatus | null;
  maxRetries: number;
  running: boolean;
  hallucinationCheckEnabled: boolean;
}

type NodeVisualState = "idle" | "active" | "passed" | "warn" | "failed" | "abstain";

function getNodeColors(state: NodeVisualState): {
  fill: string;
  stroke: string;
  text: string;
  sub: string;
} {
  switch (state) {
    case "active":
      return { fill: "#EEF2FF", stroke: "#4F46E5", text: "#111827", sub: "#4338CA" };
    case "passed":
      return { fill: "#ECFDF5", stroke: "#059669", text: "#064E3B", sub: "#059669" };
    case "warn":
      return { fill: "#FFFBEB", stroke: "#D97706", text: "#78350F", sub: "#B45309" };
    case "failed":
      return { fill: "#FFF1F2", stroke: "#E11D48", text: "#881337", sub: "#BE123C" };
    case "abstain":
      return { fill: "#EEF2FF", stroke: "#4F46E5", text: "#312E81", sub: "#4338CA" };
    default:
      return { fill: "#FFFFFF", stroke: "#D1D5DB", text: "#111827", sub: "#6B7280" };
  }
}

export function CyclicGraphCanvas({
  activeNode,
  visitedNodes,
  passHistory,
  finalStatus,
  maxRetries,
  running,
  hallucinationCheckEnabled,
}: CyclicGraphCanvasProps) {
  const visited = new Set(visitedNodes);
  const retried = visited.has("rewrite_query");
  const revised = visited.has("revise_draft");
  const abstained = finalStatus === "abstain" || visited.has("abstain");
  const verified = finalStatus === "verified" || finalStatus === "revised";
  const latestPass = passHistory[passHistory.length - 1];
  const pass1 = passHistory[0];

  const stateFor = (node: string): NodeVisualState => {
    if (running && activeNode === node) return "active";
    if (node === "retrieve") {
      if (visited.has("retrieve")) return retried ? "warn" : "passed";
      return "idle";
    }
    if (node === "grade_chunks") {
      if (!visited.has("grade_chunks")) return "idle";
      if (latestPass?.passed_gate) return "passed";
      if (abstained) return "failed";
      return "warn";
    }
    if (node === "rewrite_query") {
      return retried ? "warn" : "idle";
    }
    if (node === "generate_answer") {
      return visited.has("generate_answer") ? "passed" : "idle";
    }
    if (node === "hallucination_check") {
      if (!hallucinationCheckEnabled) return "idle";
      if (!visited.has("hallucination_check")) return "idle";
      return revised ? "warn" : verified ? "passed" : "failed";
    }
    if (node === "revise_draft") {
      return revised ? "warn" : "idle";
    }
    if (node === "verified") {
      return verified ? "passed" : "idle";
    }
    if (node === "abstain") {
      return abstained ? "abstain" : "idle";
    }
    return "idle";
  };

  const passBadgeLabel = (() => {
    if (running) {
      return `PASS ${Math.max(1, passHistory.length + 1)}/${1 + maxRetries} LIVE`;
    }
    if (passHistory.length === 0) {
      return `MAX ${1 + maxRetries} PASSES`;
    }
    if (passHistory.length > 1) {
      return `PASS 1/${1 + maxRetries} -> RETRY -> PASS ${passHistory.length}/${1 + maxRetries}`;
    }
    return `PASS 1/${1 + maxRetries} DONE`;
  })();

  const retrieveColors = getNodeColors(stateFor("retrieve"));
  const gradeColors = getNodeColors(stateFor("grade_chunks"));
  const rewriteColors = getNodeColors(stateFor("rewrite_query"));
  const genColors = getNodeColors(stateFor("generate_answer"));
  const hallColors = getNodeColors(stateFor("hallucination_check"));
  const reviseColors = getNodeColors(stateFor("revise_draft"));
  const verifiedColors = getNodeColors(stateFor("verified"));
  const abstainColors = getNodeColors(stateFor("abstain"));

  const pass1Label = pass1
    ? `${pass1.relevant_count}/${pass1.chunks.length} rel`
    : "dense vector";
  const latestLabel = latestPass
    ? `${latestPass.relevant_count}/${latestPass.chunks.length} rel`
    : "score >= gate";

  return (
    <section className="panel-card overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E5E7EB] px-4 sm:px-5 py-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <h2 className="font-[family-name:var(--font-display)] text-[15px] font-semibold text-[#111827] whitespace-nowrap">
            Cyclic Control-Loop Graph
          </h2>
          {running && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[#C7D2FE] bg-[#EEF2FF] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[#4338CA] whitespace-nowrap shrink-0">
              <span className="h-1.5 w-1.5 rounded-full bg-[#4F46E5] signal-node-active" />
              Streaming SSE
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center rounded-full border border-[#E5E7EB] bg-[#F9FAFB] px-2.5 py-1 font-mono text-[11px] font-medium text-[#111827] tabular-nums whitespace-nowrap shrink-0">
            {passBadgeLabel}
          </span>
          {finalStatus && (
            <span
              className={`inline-flex items-center rounded-full border px-2.5 py-1 font-mono text-[11px] font-semibold uppercase tracking-wide whitespace-nowrap shrink-0 ${
                finalStatus === "verified"
                  ? "border-[#A7F3D0] bg-[#ECFDF5] text-[#065F46]"
                  : finalStatus === "revised"
                    ? "border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]"
                    : "border-[#C7D2FE] bg-[#EEF2FF] text-[#3730A3]"
              }`}
            >
              {finalStatus}
            </span>
          )}
        </div>
      </div>

      <div className="overflow-x-auto bg-[#FCFCFB] px-3 py-4 sm:px-5 sm:py-5">
        <svg
          viewBox="0 0 980 280"
          className="mx-auto block w-full min-w-[740px] max-w-[1060px]"
          role="img"
          aria-label="Cyclic Corrective RAG state machine graph showing retrieve, grade_chunks, rewrite_query loop, generate_answer, hallucination_check, revise_draft loop, verified, and abstain nodes."
        >
          <defs>
            <marker id="arrow-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 8 5 L 0 9 z" fill="#9CA3AF" />
            </marker>
            <marker id="arrow-emerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 8 5 L 0 9 z" fill="#059669" />
            </marker>
            <marker id="arrow-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 8 5 L 0 9 z" fill="#D97706" />
            </marker>
            <marker id="arrow-rose" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 8 5 L 0 9 z" fill="#E11D48" />
            </marker>
            <marker id="arrow-indigo" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 8 5 L 0 9 z" fill="#4F46E5" />
            </marker>
          </defs>

          {/* Subtle graph grid dots */}
          <pattern id="loop-grid" width="24" height="24" patternUnits="userSpaceOnUse">
            <circle cx="2" cy="2" r="0.9" fill="#E5E7EB" />
          </pattern>
          <rect x="0" y="0" width="980" height="280" fill="url(#loop-grid)" />

          {/* Main forward edges */}
          <line x1="168" y1="92" x2="218" y2="92" stroke={visited.has("grade_chunks") ? "#059669" : "#9CA3AF"} strokeWidth="2" markerEnd={visited.has("grade_chunks") ? "url(#arrow-emerald)" : "url(#arrow-muted)"} />
          <line x1="368" y1="92" x2="430" y2="92" stroke={visited.has("generate_answer") ? "#059669" : "#9CA3AF"} strokeWidth="2" markerEnd={visited.has("generate_answer") ? "url(#arrow-emerald)" : "url(#arrow-muted)"} />
          <line x1="580" y1="92" x2="628" y2="92" stroke={visited.has("hallucination_check") ? "#059669" : "#9CA3AF"} strokeWidth="2" strokeDasharray={hallucinationCheckEnabled ? undefined : "5 4"} markerEnd={visited.has("hallucination_check") ? "url(#arrow-emerald)" : "url(#arrow-muted)"} />

          {/* Forward edge to Verified */}
          <path
            d="M 786 78 L 832 78"
            fill="none"
            stroke={verified ? "#059669" : "#9CA3AF"}
            strokeWidth="2.2"
            markerEnd={verified ? "url(#arrow-emerald)" : "url(#arrow-muted)"}
          />

          {/* Retry arc: grade_chunks -> rewrite_query -> retrieve */}
          <path
            d="M 294 126 C 294 166, 270 176, 250 184"
            fill="none"
            stroke={retried ? "#D97706" : "#CBD5E1"}
            strokeWidth={retried ? "2.4" : "1.8"}
            strokeDasharray={retried ? "7 5" : "4 4"}
            className={retried && (running || activeNode === "rewrite_query") ? "signal-dash-active" : undefined}
            markerEnd={retried ? "url(#arrow-amber)" : "url(#arrow-muted)"}
          />
          <path
            d="M 118 206 C 72 206, 56 172, 76 128"
            fill="none"
            stroke={retried ? "#D97706" : "#CBD5E1"}
            strokeWidth={retried ? "2.4" : "1.8"}
            strokeDasharray="7 5"
            className={retried ? "signal-dash-active" : undefined}
            markerEnd={retried ? "url(#arrow-amber)" : "url(#arrow-muted)"}
          />
          <text x="58" y="166" fontSize="10" fontFamily="var(--font-mono)" fill={retried ? "#B45309" : "#6B7280"} fontWeight="600">
            hybrid RRF
          </text>

          {/* Revise arc: hallucination_check -> revise_draft -> hallucination_check */}
          <path
            d="M 700 126 L 700 174"
            fill="none"
            stroke={revised ? "#E11D48" : "#CBD5E1"}
            strokeWidth={revised ? "2.4" : "1.8"}
            strokeDasharray={revised ? "6 4" : "4 4"}
            markerEnd={revised ? "url(#arrow-rose)" : "url(#arrow-muted)"}
          />
          <path
            d="M 632 206 C 594 206, 594 148, 636 122"
            fill="none"
            stroke={revised ? "#D97706" : "#CBD5E1"}
            strokeWidth={revised ? "2.2" : "1.6"}
            strokeDasharray="6 4"
            className={revised ? "signal-dash-active" : undefined}
            markerEnd={revised ? "url(#arrow-amber)" : "url(#arrow-muted)"}
          />
          <text x="712" y="156" fontSize="10" fontFamily="var(--font-mono)" fill={revised ? "#BE123C" : "#6B7280"} fontWeight="600">
            drift
          </text>

          {/* Abstain routes from grade_chunks & hallucination_check */}
          <path
            d="M 332 126 C 332 252, 760 252, 832 212"
            fill="none"
            stroke={abstained ? "#4F46E5" : "#E5E7EB"}
            strokeWidth={abstained ? "2.4" : "1.5"}
            strokeDasharray="5 4"
            markerEnd={abstained ? "url(#arrow-indigo)" : "url(#arrow-muted)"}
          />
          <path
            d="M 756 126 C 780 156, 804 176, 832 186"
            fill="none"
            stroke={abstained && visited.has("hallucination_check") ? "#4F46E5" : "#E5E7EB"}
            strokeWidth={abstained && visited.has("hallucination_check") ? "2.2" : "1.5"}
            strokeDasharray="4 4"
          />

          {/* Edge annotations */}
          <text x="380" y="82" fontSize="10" fontFamily="var(--font-mono)" fill="#6B7280">
            ok
          </text>
          <text x="480" y="244" fontSize="10" fontFamily="var(--font-mono)" fill={abstained ? "#4338CA" : "#6B7280"} fontWeight="600">
            exhausted / zero verified evidence
          </text>

          {/* Node 1: retrieve */}
          <g className={running && activeNode === "retrieve" ? "signal-node-active" : undefined}>
            <rect x="24" y="58" width="144" height="68" rx="10" fill={retrieveColors.fill} stroke={retrieveColors.stroke} strokeWidth="2" />
            <text x="96" y="87" textAnchor="middle" fontSize="13" fontWeight="700" fontFamily="var(--font-display)" fill={retrieveColors.text}>
              retrieve
            </text>
            <text x="96" y="106" textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill={retrieveColors.sub}>
              {retried ? "dense -> hybrid" : "dense vector"}
            </text>
          </g>

          {/* Node 2: grade_chunks */}
          <g className={running && activeNode === "grade_chunks" ? "signal-node-active" : undefined}>
            <rect x="220" y="58" width="148" height="68" rx="10" fill={gradeColors.fill} stroke={gradeColors.stroke} strokeWidth="2" />
            <text x="294" y="87" textAnchor="middle" fontSize="13" fontWeight="700" fontFamily="var(--font-display)" fill={gradeColors.text}>
              grade_chunks
            </text>
            <text x="294" y="106" textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill={gradeColors.sub}>
              {passHistory.length > 1 ? `${pass1Label} -> ${latestLabel}` : pass1Label}
            </text>
          </g>

          {/* Node 3: rewrite_query (loop node) */}
          <g className={running && activeNode === "rewrite_query" ? "signal-node-active" : undefined}>
            <rect x="120" y="176" width="176" height="60" rx="10" fill={rewriteColors.fill} stroke={rewriteColors.stroke} strokeWidth="2" />
            <text x="208" y="202" textAnchor="middle" fontSize="12.5" fontWeight="700" fontFamily="var(--font-display)" fill={rewriteColors.text}>
              rewrite_query
            </text>
            <text x="208" y="220" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill={rewriteColors.sub}>
              {retried ? `${passHistory.length - 1} rewrite(s) run` : "expand + decompose"}
            </text>
          </g>

          {/* Node 4: generate_answer */}
          <g className={running && activeNode === "generate_answer" ? "signal-node-active" : undefined}>
            <rect x="432" y="58" width="148" height="68" rx="10" fill={genColors.fill} stroke={genColors.stroke} strokeWidth="2" />
            <text x="506" y="87" textAnchor="middle" fontSize="12.5" fontWeight="700" fontFamily="var(--font-display)" fill={genColors.text}>
              generate_answer
            </text>
            <text x="506" y="106" textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill={genColors.sub}>
              cited synthesis
            </text>
          </g>

          {/* Node 5: hallucination_check */}
          <g className={running && activeNode === "hallucination_check" ? "signal-node-active" : undefined}>
            <rect x="630" y="58" width="156" height="68" rx="10" fill={hallColors.fill} stroke={hallColors.stroke} strokeWidth="2" />
            <text x="708" y="87" textAnchor="middle" fontSize="12.5" fontWeight="700" fontFamily="var(--font-display)" fill={hallColors.text}>
              hallucination_check
            </text>
            <text x="708" y="106" textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill={hallColors.sub}>
              {hallucinationCheckEnabled ? "verbatim numbers" : "disabled"}
            </text>
          </g>

          {/* Node 6: revise_draft (loop node) */}
          <g className={running && activeNode === "revise_draft" ? "signal-node-active" : undefined}>
            <rect x="634" y="176" width="144" height="58" rx="10" fill={reviseColors.fill} stroke={reviseColors.stroke} strokeWidth="2" />
            <text x="706" y="201" textAnchor="middle" fontSize="12.5" fontWeight="700" fontFamily="var(--font-display)" fill={reviseColors.text}>
              revise_draft
            </text>
            <text x="706" y="218" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill={reviseColors.sub}>
              strip unverified
            </text>
          </g>

          {/* Terminal A: verified / revised */}
          <g>
            <rect x="834" y="48" width="124" height="60" rx="10" fill={verifiedColors.fill} stroke={verifiedColors.stroke} strokeWidth="2.2" />
            <text x="896" y="74" textAnchor="middle" fontSize="12.5" fontWeight="700" fontFamily="var(--font-display)" fill={verifiedColors.text}>
              {finalStatus === "revised" ? "REVISED" : "VERIFIED"}
            </text>
            <text x="896" y="92" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill={verifiedColors.sub}>
              grounded output
            </text>
          </g>

          {/* Terminal B: abstain */}
          <g>
            <rect x="834" y="166" width="124" height="60" rx="10" fill={abstainColors.fill} stroke={abstainColors.stroke} strokeWidth="2.2" />
            <text x="896" y="192" textAnchor="middle" fontSize="12.5" fontWeight="700" fontFamily="var(--font-display)" fill={abstainColors.text}>
              ABSTAIN
            </text>
            <text x="896" y="210" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill={abstainColors.sub}>
              human escalate
            </text>
          </g>
        </svg>
      </div>
    </section>
  );
}
