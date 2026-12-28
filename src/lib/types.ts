export type GradeLabel = "RELEVANT" | "WEAK" | "IRRELEVANT";
export type RetrievalMode = "dense_only" | "hybrid_rrf";
export type FinalStatus = "verified" | "revised" | "abstain";
export type SupportStatus = "SUPPORTED" | "UNSUPPORTED";

export interface PresetQuery {
  key: string;
  label: string;
  category: string;
  query: string;
  description: string;
  expected_outcome: FinalStatus;
  simulate_hallucination: boolean;
  recommended_threshold: number;
  recommended_max_retries: number;
}

export interface GradedChunk {
  id: string;
  doc_id: string;
  doc_code: string;
  doc_title: string;
  category: string;
  chunk_index: number;
  content: string;
  vector_score: number;
  lexical_score: number;
  rrf_score: number;
  dense_component: number;
  entity_component: number;
  lexical_component: number;
  relevance_score: number;
  grade: GradeLabel;
  matched_entities: string[];
  reason: string;
  untrusted_injection: boolean;
  injection_signals: string[];
}

export interface RewriteRecord {
  attempt: number;
  strategy: string;
  before_query: string;
  after_query: string;
  added_terms: string[];
  next_mode: RetrievalMode;
  next_top_k: number;
  rationale: string;
  provider: string;
}

export interface PassSnapshot {
  pass_number: number;
  query_used: string;
  retrieval_mode: RetrievalMode;
  top_k_requested: number;
  chunks: GradedChunk[];
  relevant_count: number;
  weak_count: number;
  irrelevant_count: number;
  injection_count: number;
  avg_relevance: number;
  passed_gate: boolean;
  rewrite_applied: RewriteRecord | null;
  duration_ms: number;
}

export interface ClaimVerification {
  sentence: string;
  status: SupportStatus;
  overlap_score: number;
  cited_doc_codes: string[];
  numeric_tokens: string[];
  unverified_tokens: string[];
  reason: string;
}

export interface HallucinationReport {
  checked: boolean;
  passed: boolean;
  total_claims: number;
  supported_claims: number;
  unsupported_claims: number;
  stripped_claims: string[];
  claims: ClaimVerification[];
  simulated_drift_injected: boolean;
  revision_applied: boolean;
}

export interface LinearBaselineResult {
  query: string;
  retrieval_mode: "dense_only";
  top_k: number;
  chunks: GradedChunk[];
  relevant_count: number;
  avg_relevance: number;
  answer: string;
  risk_flag: string;
  ungrounded_claim_warning: boolean;
}

export interface TraceRecord {
  trace_id: string;
  workspace_id: string;
  original_query: string;
  preset_key: string | null;
  final_status: FinalStatus;
  engine_mode: string;
  retry_count: number;
  revision_count: number;
  relevance_threshold: number;
  max_retries: number;
  hallucination_check_enabled: boolean;
  linear_answer: string;
  crag_answer: string;
  linear_summary: LinearBaselineResult;
  pass_history: PassSnapshot[];
  grade_summary: {
    passes_executed?: number;
    pass1_relevant?: number;
    final_relevant?: number;
    total_rewrites?: number;
    total_revisions?: number;
    injection_alerts?: number;
    rrf_k?: number;
  };
  hallucination_report: HallucinationReport;
  node_sequence: string[];
  escalate_to_human: boolean;
  latency_ms: number;
  created_at: string;
}

export interface RunPayload {
  query: string;
  relevance_threshold: number;
  max_retries: number;
  min_relevant: number;
  top_k: number;
  hallucination_check_enabled: boolean;
  simulate_hallucination: boolean;
  preset_key?: string | null;
  use_external_llm?: boolean;
}

export interface DocumentSummary {
  id: string;
  doc_code: string;
  title: string;
  category: string;
  content: string;
  chunk_count: number;
  is_seeded: boolean;
  is_custom: boolean;
  has_injection_warning: boolean;
  created_at: string;
}

export interface DocumentCreateResponse {
  document: DocumentSummary;
  chunks_created: number;
  injection_signals: string[];
}

export interface HealthResponse {
  status: string;
  storage_backend: string;
  lexical_engine: string;
  llm_provider: string;
  embedding_model: string;
  document_count: number;
  chunk_count: number;
  trace_count: number;
}

export interface StreamEvent {
  event: string;
  data: Record<string, unknown>;
}
