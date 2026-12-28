"""Cyclic LangGraph StateGraph implementing Corrective RAG (CRAG) and Self-RAG."""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from looprag.config import (
    ABSTAIN_MESSAGE,
    DEFAULT_MAX_ANSWER_REVISIONS,
    DEFAULT_RRF_K,
    Settings,
)
from looprag.grader import grade_chunk, optional_llm_grade, verify_answer_grounding
from looprag.models import (
    ChunkRecord,
    FinalStatus,
    GradedChunk,
    HallucinationReport,
    PassSnapshot,
    RetrievalMode,
    RewriteRecord,
    RunRequest,
    TraceRecord,
)
from looprag.retrieval import build_linear_baseline, synthesize_extractive_answer
from looprag.rewriter import rewrite_query

RetrieverFn = Callable[[str, RetrievalMode, int], Awaitable[list[ChunkRecord]]]
EventEmitFn = Callable[[dict[str, Any]], Awaitable[None]]


class CRAGState(TypedDict):
    original_query: str
    active_query: str
    retrieval_mode: RetrievalMode
    top_k: int
    base_top_k: int
    relevance_threshold: float
    min_relevant: int
    max_retries: int
    hallucination_check_enabled: bool
    simulate_hallucination: bool
    use_external_llm: bool
    pass_number: int
    rewrite_attempts: int
    revision_attempts: int
    pass1_raw_chunks: list[ChunkRecord]
    current_raw_chunks: list[ChunkRecord]
    current_graded: list[GradedChunk]
    best_relevant: list[GradedChunk]
    pass_history: list[PassSnapshot]
    draft_answer: str
    final_answer: str
    final_status: FinalStatus
    hallucination_report: HallucinationReport | None
    node_sequence: list[str]
    engine_mode: str
    escalate_to_human: bool
    last_pass_started: float
    pending_rewrite: RewriteRecord | None
    stripped_claims: list[str]


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _ms_since(start: float) -> int:
    return max(0, int((time.perf_counter() - start) * 1000))


async def run_crag_pipeline(
    *,
    workspace_id: str,
    request: RunRequest,
    retriever: RetrieverFn,
    settings: Settings,
    emit: EventEmitFn | None = None,
) -> TraceRecord:
    """Execute the cyclic LangGraph CRAG/Self-RAG control loop and return a complete TraceRecord."""
    run_start = time.perf_counter()
    trace_id = f"tr_{uuid.uuid4().hex[:12]}"

    async def notify(event_type: str, payload: dict[str, Any]) -> None:
        if emit is not None:
            await emit({"event": event_type, "trace_id": trace_id, **payload})

    async def retrieve_node(state: CRAGState) -> dict[str, Any]:
        pass_start = time.perf_counter()
        pass_num = state["pass_number"] + 1
        mode = state["retrieval_mode"]
        top_k = state["top_k"]
        query_used = state["active_query"]

        raw_chunks = await retriever(query_used, mode, top_k)
        seq = [*state["node_sequence"], "retrieve"]

        await notify(
            "node_enter",
            {
                "node": "retrieve",
                "pass_number": pass_num,
                "retrieval_mode": mode,
                "query": query_used,
                "top_k": top_k,
                "chunks_fetched": len(raw_chunks),
            },
        )
        updates: dict[str, Any] = {
            "pass_number": pass_num,
            "current_raw_chunks": raw_chunks,
            "node_sequence": seq,
            "last_pass_started": pass_start,
        }
        if pass_num == 1:
            updates["pass1_raw_chunks"] = raw_chunks
        return updates

    async def grade_chunks_node(state: CRAGState) -> dict[str, Any]:
        graded: list[GradedChunk] = []
        engine_mode = state["engine_mode"]
        for ch in state["current_raw_chunks"]:
            llm_override = None
            if state["use_external_llm"] and (settings.gemini_api_key or settings.openai_api_key):
                llm_override = await optional_llm_grade(state["original_query"], ch, settings)
                if llm_override is not None:
                    engine_mode = f"llm_{settings.llm_provider}"
            graded.append(
                grade_chunk(
                    state["original_query"],
                    ch,
                    state["relevance_threshold"],
                    llm_override=llm_override,
                    active_query=state["active_query"],
                )
            )
        graded.sort(key=lambda c: c.relevance_score, reverse=True)

        rel_chunks = [c for c in graded if c.grade == "RELEVANT" and not c.untrusted_injection]
        weak_count = sum(1 for c in graded if c.grade == "WEAK")
        irrel_count = sum(1 for c in graded if c.grade == "IRRELEVANT")
        inj_count = sum(1 for c in graded if c.untrusted_injection)
        avg_rel = round(sum(c.relevance_score for c in graded) / len(graded), 3) if graded else 0.0
        passed_gate = len(rel_chunks) >= state["min_relevant"]

        # Retain best unique relevant evidence accumulated across passes.
        best_map = {c.id: c for c in state["best_relevant"]}
        for ch in rel_chunks:
            if ch.id not in best_map or ch.relevance_score > best_map[ch.id].relevance_score:
                best_map[ch.id] = ch
        best_relevant = sorted(best_map.values(), key=lambda c: c.relevance_score, reverse=True)

        snapshot = PassSnapshot(
            pass_number=state["pass_number"],
            query_used=state["active_query"],
            retrieval_mode=state["retrieval_mode"],
            top_k_requested=state["top_k"],
            chunks=graded,
            relevant_count=len(rel_chunks),
            weak_count=weak_count,
            irrelevant_count=irrel_count,
            injection_count=inj_count,
            avg_relevance=avg_rel,
            passed_gate=passed_gate,
            rewrite_applied=state["pending_rewrite"],
            duration_ms=_ms_since(state["last_pass_started"]),
        )
        history = [*state["pass_history"], snapshot]
        seq = [*state["node_sequence"], "grade_chunks"]

        await notify(
            "pass_graded",
            {
                "node": "grade_chunks",
                "snapshot": snapshot.model_dump(),
            },
        )
        return {
            "current_graded": graded,
            "best_relevant": best_relevant,
            "pass_history": history,
            "pending_rewrite": None,
            "node_sequence": seq,
            "engine_mode": engine_mode,
        }

    def route_after_grade(state: CRAGState) -> Literal["rewrite_query", "generate_answer", "abstain"]:
        latest = state["pass_history"][-1]
        if latest.passed_gate:
            return "generate_answer"
        if state["rewrite_attempts"] < state["max_retries"]:
            return "rewrite_query"
        if state["best_relevant"]:
            return "generate_answer"
        return "abstain"

    async def rewrite_query_node(state: CRAGState) -> dict[str, Any]:
        next_attempt = state["rewrite_attempts"] + 1
        rec = await rewrite_query(
            state["original_query"],
            state["active_query"],
            next_attempt,
            state["top_k"],
            settings,
            use_external_llm=state["use_external_llm"],
        )
        engine_mode = state["engine_mode"]
        if rec.provider != "deterministic":
            engine_mode = f"llm_{rec.provider}"
        seq = [*state["node_sequence"], "rewrite_query"]

        await notify(
            "query_rewritten",
            {
                "node": "rewrite_query",
                "rewrite": rec.model_dump(),
                "pass_number": state["pass_number"],
            },
        )
        return {
            "active_query": rec.after_query,
            "retrieval_mode": rec.next_mode,
            "top_k": rec.next_top_k,
            "rewrite_attempts": next_attempt,
            "pending_rewrite": rec,
            "node_sequence": seq,
            "engine_mode": engine_mode,
        }

    async def generate_answer_node(state: CRAGState) -> dict[str, Any]:
        evidence = state["best_relevant"] or [
            c for c in state["current_graded"] if c.grade == "RELEVANT" and not c.untrusted_injection
        ]
        draft = synthesize_extractive_answer(
            state["original_query"],
            evidence,
            simulate_hallucination=state["simulate_hallucination"],
        )
        seq = [*state["node_sequence"], "generate_answer"]
        await notify(
            "node_enter",
            {
                "node": "generate_answer",
                "draft_preview": draft[:240],
                "evidence_count": len(evidence),
            },
        )
        return {
            "draft_answer": draft,
            "node_sequence": seq,
        }

    def route_after_generate(state: CRAGState) -> Literal["hallucination_check", "finalize_verified"]:
        if state["hallucination_check_enabled"]:
            return "hallucination_check"
        return "finalize_verified"

    async def hallucination_check_node(state: CRAGState) -> dict[str, Any]:
        evidence = state["best_relevant"]
        report = verify_answer_grounding(
            state["draft_answer"],
            evidence,
            simulated_drift_injected=state["simulate_hallucination"],
        )
        if state["revision_attempts"] > 0:
            report = report.model_copy(
                update={
                    "revision_applied": True,
                    "stripped_claims": list(state["stripped_claims"]),
                }
            )
        seq = [*state["node_sequence"], "hallucination_check"]
        await notify(
            "hallucination_checked",
            {
                "node": "hallucination_check",
                "report": report.model_dump(),
            },
        )
        return {
            "hallucination_report": report,
            "node_sequence": seq,
        }

    def route_after_hallucination(
        state: CRAGState,
    ) -> Literal["finalize_verified", "revise_draft", "abstain"]:
        report = state["hallucination_report"]
        if report is None:
            return "finalize_verified"
        if report.passed:
            return "finalize_verified"
        if report.supported_claims > 0 and state["revision_attempts"] < DEFAULT_MAX_ANSWER_REVISIONS:
            return "revise_draft"
        if report.supported_claims > 0 and state["revision_attempts"] >= DEFAULT_MAX_ANSWER_REVISIONS:
            return "finalize_verified"
        return "abstain"

    async def revise_draft_node(state: CRAGState) -> dict[str, Any]:
        report = state["hallucination_report"]
        supported_sentences = [c.sentence for c in report.claims if c.status == "SUPPORTED"] if report else []
        stripped = [c.sentence for c in report.claims if c.status == "UNSUPPORTED"] if report else []
        revised_answer = " ".join(supported_sentences).strip()
        if stripped:
            revised_answer = (
                f"{revised_answer} Note: removed {len(stripped)} unverified claim(s) failing verbatim grounding."
            ).strip()
        seq = [*state["node_sequence"], "revise_draft"]
        await notify(
            "draft_revised",
            {
                "node": "revise_draft",
                "stripped_claims": stripped,
                "revised_answer": revised_answer,
            },
        )
        return {
            "draft_answer": revised_answer,
            "revision_attempts": state["revision_attempts"] + 1,
            "stripped_claims": [*state["stripped_claims"], *stripped],
            "node_sequence": seq,
        }

    async def finalize_verified_node(state: CRAGState) -> dict[str, Any]:
        status: FinalStatus = "revised" if state["revision_attempts"] > 0 else "verified"
        report = state["hallucination_report"]
        if report is None:
            report = HallucinationReport(
                checked=False,
                passed=True,
                total_claims=0,
                supported_claims=0,
                unsupported_claims=0,
                claims=[],
            )
        seq = [*state["node_sequence"], status]
        await notify(
            "node_enter",
            {
                "node": status,
                "final_status": status,
            },
        )
        return {
            "final_answer": state["draft_answer"],
            "final_status": status,
            "hallucination_report": report,
            "escalate_to_human": False,
            "node_sequence": seq,
        }

    async def abstain_node(state: CRAGState) -> dict[str, Any]:
        seq = [*state["node_sequence"], "abstain"]
        report = state["hallucination_report"] or HallucinationReport(
            checked=state["hallucination_check_enabled"],
            passed=False,
            total_claims=0,
            supported_claims=0,
            unsupported_claims=0,
            claims=[],
        )
        await notify(
            "node_enter",
            {
                "node": "abstain",
                "final_status": "abstain",
                "escalate_to_human": True,
            },
        )
        return {
            "final_answer": ABSTAIN_MESSAGE,
            "final_status": "abstain",
            "hallucination_report": report,
            "escalate_to_human": True,
            "node_sequence": seq,
        }

    workflow = StateGraph(CRAGState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_chunks", grade_chunks_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("generate_answer", generate_answer_node)
    workflow.add_node("hallucination_check", hallucination_check_node)
    workflow.add_node("revise_draft", revise_draft_node)
    workflow.add_node("finalize_verified", finalize_verified_node)
    workflow.add_node("abstain", abstain_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_chunks")
    workflow.add_conditional_edges(
        "grade_chunks",
        route_after_grade,
        {
            "rewrite_query": "rewrite_query",
            "generate_answer": "generate_answer",
            "abstain": "abstain",
        },
    )
    # Explicit cyclic control loop: rewrite_query -> retrieve (bounded by max_retries).
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_conditional_edges(
        "generate_answer",
        route_after_generate,
        {
            "hallucination_check": "hallucination_check",
            "finalize_verified": "finalize_verified",
        },
    )
    workflow.add_conditional_edges(
        "hallucination_check",
        route_after_hallucination,
        {
            "finalize_verified": "finalize_verified",
            "revise_draft": "revise_draft",
            "abstain": "abstain",
        },
    )
    workflow.add_edge("revise_draft", "hallucination_check")
    workflow.add_edge("finalize_verified", END)
    workflow.add_edge("abstain", END)

    app = workflow.compile()

    initial_state: CRAGState = {
        "original_query": request.query.strip(),
        "active_query": request.query.strip(),
        "retrieval_mode": "dense_only",
        "top_k": request.top_k,
        "base_top_k": request.top_k,
        "relevance_threshold": request.relevance_threshold,
        "min_relevant": request.min_relevant,
        "max_retries": request.max_retries,
        "hallucination_check_enabled": request.hallucination_check_enabled,
        "simulate_hallucination": request.simulate_hallucination,
        "use_external_llm": request.use_external_llm,
        "pass_number": 0,
        "rewrite_attempts": 0,
        "revision_attempts": 0,
        "pass1_raw_chunks": [],
        "current_raw_chunks": [],
        "current_graded": [],
        "best_relevant": [],
        "pass_history": [],
        "draft_answer": "",
        "final_answer": "",
        "final_status": "abstain",
        "hallucination_report": None,
        "node_sequence": [],
        "engine_mode": "deterministic_fallback" if request.use_external_llm else "deterministic",
        "escalate_to_human": False,
        "last_pass_started": run_start,
        "pending_rewrite": None,
        "stripped_claims": [],
    }

    final_state = await app.ainvoke(initial_state)

    linear_result = build_linear_baseline(
        request.query.strip(),
        final_state["pass1_raw_chunks"],
        request.relevance_threshold,
        request.top_k,
        simulate_hallucination=request.simulate_hallucination,
    )

    history: list[PassSnapshot] = final_state["pass_history"]
    grade_summary = {
        "passes_executed": len(history),
        "pass1_relevant": history[0].relevant_count if history else 0,
        "final_relevant": len(final_state["best_relevant"]),
        "total_rewrites": final_state["rewrite_attempts"],
        "total_revisions": final_state["revision_attempts"],
        "injection_alerts": sum(p.injection_count for p in history),
        "rrf_k": DEFAULT_RRF_K,
    }

    trace = TraceRecord(
        trace_id=trace_id,
        workspace_id=workspace_id,
        original_query=request.query.strip(),
        preset_key=request.preset_key,
        final_status=final_state["final_status"],
        engine_mode=final_state["engine_mode"],
        retry_count=final_state["rewrite_attempts"],
        revision_count=final_state["revision_attempts"],
        relevance_threshold=request.relevance_threshold,
        max_retries=request.max_retries,
        hallucination_check_enabled=request.hallucination_check_enabled,
        linear_answer=linear_result.answer,
        crag_answer=final_state["final_answer"],
        linear_summary=linear_result,
        pass_history=history,
        grade_summary=grade_summary,
        hallucination_report=final_state["hallucination_report"],
        node_sequence=final_state["node_sequence"],
        escalate_to_human=final_state["escalate_to_human"],
        latency_ms=_ms_since(run_start),
        created_at=_now_iso(),
    )
    return trace
