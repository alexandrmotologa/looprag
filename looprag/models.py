"""Pydantic v2 contracts for looprag REST, SSE, and LangGraph state."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

GradeLabel = Literal["RELEVANT", "WEAK", "IRRELEVANT"]
RetrievalMode = Literal["dense_only", "hybrid_rrf"]
FinalStatus = Literal["verified", "revised", "abstain"]
SupportStatus = Literal["SUPPORTED", "UNSUPPORTED"]


class PresetQuery(BaseModel):
    key: str
    label: str
    category: str
    query: str
    description: str
    expected_outcome: FinalStatus
    simulate_hallucination: bool = False
    recommended_threshold: float = 0.48
    recommended_max_retries: int = 2


class ChunkRecord(BaseModel):
    id: str
    doc_id: str
    doc_code: str
    doc_title: str
    category: str
    chunk_index: int
    content: str
    token_count: int = 0
    vector_score: float = 0.0
    lexical_score: float = 0.0
    rrf_score: float = 0.0
    is_seeded: bool = True


class GradedChunk(BaseModel):
    id: str
    doc_id: str
    doc_code: str
    doc_title: str
    category: str
    chunk_index: int
    content: str
    vector_score: float
    lexical_score: float
    rrf_score: float
    dense_component: float
    entity_component: float
    lexical_component: float
    relevance_score: float
    grade: GradeLabel
    matched_entities: list[str] = Field(default_factory=list)
    reason: str
    untrusted_injection: bool = False
    injection_signals: list[str] = Field(default_factory=list)


class RewriteRecord(BaseModel):
    attempt: int
    strategy: str
    before_query: str
    after_query: str
    added_terms: list[str] = Field(default_factory=list)
    next_mode: RetrievalMode
    next_top_k: int
    rationale: str
    provider: str = "deterministic"


class PassSnapshot(BaseModel):
    pass_number: int
    query_used: str
    retrieval_mode: RetrievalMode
    top_k_requested: int
    chunks: list[GradedChunk]
    relevant_count: int
    weak_count: int
    irrelevant_count: int
    injection_count: int = 0
    avg_relevance: float
    passed_gate: bool
    rewrite_applied: RewriteRecord | None = None
    duration_ms: int = 0


class ClaimVerification(BaseModel):
    sentence: str
    status: SupportStatus
    overlap_score: float
    cited_doc_codes: list[str] = Field(default_factory=list)
    numeric_tokens: list[str] = Field(default_factory=list)
    unverified_tokens: list[str] = Field(default_factory=list)
    reason: str


class HallucinationReport(BaseModel):
    checked: bool
    passed: bool
    total_claims: int
    supported_claims: int
    unsupported_claims: int
    stripped_claims: list[str] = Field(default_factory=list)
    claims: list[ClaimVerification] = Field(default_factory=list)
    simulated_drift_injected: bool = False
    revision_applied: bool = False


class LinearBaselineResult(BaseModel):
    query: str
    retrieval_mode: Literal["dense_only"] = "dense_only"
    top_k: int
    chunks: list[GradedChunk]
    relevant_count: int
    avg_relevance: float
    answer: str
    risk_flag: str
    ungrounded_claim_warning: bool = False


class RunRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    relevance_threshold: float = Field(default=0.48, ge=0.20, le=0.85)
    max_retries: int = Field(default=2, ge=0, le=3)
    min_relevant: int = Field(default=2, ge=1, le=5)
    top_k: int = Field(default=5, ge=2, le=10)
    hallucination_check_enabled: bool = True
    simulate_hallucination: bool = False
    preset_key: str | None = Field(default=None, max_length=64)
    use_external_llm: bool = False


class TraceRecord(BaseModel):
    trace_id: str
    workspace_id: str
    original_query: str
    preset_key: str | None = None
    final_status: FinalStatus
    engine_mode: str = "deterministic"
    retry_count: int
    revision_count: int
    relevance_threshold: float
    max_retries: int
    hallucination_check_enabled: bool
    linear_answer: str
    crag_answer: str
    linear_summary: LinearBaselineResult
    pass_history: list[PassSnapshot]
    grade_summary: dict[str, Any]
    hallucination_report: HallucinationReport
    node_sequence: list[str] = Field(default_factory=list)
    escalate_to_human: bool = False
    latency_ms: int = 0
    created_at: str


class DocumentSummary(BaseModel):
    id: str
    doc_code: str
    title: str
    category: str
    content: str
    chunk_count: int
    is_seeded: bool
    is_custom: bool
    has_injection_warning: bool = False
    created_at: str


class DocumentCreateRequest(BaseModel):
    doc_code: str = Field(..., min_length=2, max_length=32)
    title: str = Field(..., min_length=3, max_length=140)
    category: str = Field(default="Custom Policy", min_length=2, max_length=48)
    content: str = Field(..., min_length=20, max_length=20_000)


class DocumentCreateResponse(BaseModel):
    document: DocumentSummary
    chunks_created: int
    injection_signals: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    storage_backend: str
    lexical_engine: str
    llm_provider: str
    embedding_model: str
    document_count: int
    chunk_count: int
    trace_count: int


class LLMGradeOutput(BaseModel):
    """Strict schema for optional LLM chunk grading."""

    grade: Literal["relevant", "partial", "irrelevant"]
    reason: str = Field(min_length=3, max_length=240)


class LLMRewriteOutput(BaseModel):
    """Strict schema for optional LLM query rewriting."""

    rewritten_query: str = Field(min_length=3, max_length=420)
    rationale: str = Field(min_length=3, max_length=240)
