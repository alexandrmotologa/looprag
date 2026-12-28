# CRAG and Self-RAG Control Loop Specification

This document specifies the mathematical scoring rules, transition guards, and failure-handling behavior executed inside `looprag/graph.py`.

## State Machine Nodes

1. **`retrieve`**: Fetches `top_k` candidate chunks from the active workspace corpus.
   - Pass 1 runs **dense-only cosine retrieval** to faithfully expose where naive semantic search fails on abbreviations, error codes, or domain slang.
   - Pass 2 and later run **Hybrid RRF** (`k = 60`), fusing normalized dense vector rank and lexical rank (`tsvector` in PostgreSQL, Okapi BM25 in SQLite).
2. **`grade_chunks`**: Evaluates each retrieved chunk against the active query with three transparent components:
   - `0.40` normalized dense cosine similarity
   - `0.35` exact code, number, currency, percentage, and uppercase acronym overlap (`ERR-402`, `20 days`, `EU`, `GDPR`, `15%`)
   - `0.25` lexical content-token coverage
   - A chunk containing indirect prompt-injection markers is flagged as `untrusted_injection=true`, receives a trust penalty, and cannot satisfy the minimum relevant count by itself.
   - Default classification bands (relative to configurable `relevance_threshold`, default `0.48`):
     - `RELEVANT`: `score >= relevance_threshold`
     - `WEAK`: `max(0.25, relevance_threshold - 0.18) <= score < relevance_threshold`
     - `IRRELEVANT`: `score < max(0.25, relevance_threshold - 0.18)`
3. **`rewrite_query`**: Triggered when `relevant_count < min_relevant` and `rewrite_attempts < max_retries`.
   - **Strategy 1 (`synonym_expansion`)**: Expands vague terms and acronyms using a deterministic SaaS/policy/engineering vocabulary map (for example `cancel` to `termination withdrawal refund notice`, `EU` to `European Union GDPR EEA`) and switches retrieval mode to `hybrid_rrf`.
   - **Strategy 2 (`entity_decomposition`)**: Removes conversational filler words, isolates core numeric/code/tier constraints, appends targeted section keywords, and doubles the candidate pool (`top_k * 2`).
   - When `GEMINI_API_KEY` or `OPENAI_API_KEY` is configured, an optional structured rewrite call is validated strictly by Pydantic before use. Any timeout, HTTP error, or schema mismatch falls back cleanly to the deterministic rewriter.
4. **`generate_answer`**: Builds a concise, extractive, sentence-cited draft from the highest-scoring `RELEVANT` chunks (or falls back to the strongest `WEAK` chunk only when `max_retries` is reached and no relevant evidence exists, so the verifier can decide whether to abstain).
   - For the built-in `Unsupported Claim Catch` diagnostic mode (explicitly marked `simulate_hallucination=true` on the preset), a synthetic drifted sentence with an altered numeric percentage is injected into the draft so users can watch the deterministic verifier catch and revise it in real time.
5. **`hallucination_check`**: Splits the draft answer into atomic sentences and verifies each sentence against the active `RELEVANT` evidence pool:
   - **`SUPPORTED`**: content-token overlap `>= 0.50` AND every numeric/percentage/currency/code token in the sentence appears verbatim in at least one cited chunk.
   - **`UNSUPPORTED`**: missing numeric/percentage/code match or insufficient lexical grounding.
   - If any sentence is unsupported and `revision_attempts < max_answer_revisions`, routes to `revise_draft`.
   - If `relevant_count == 0` or zero sentences survive verification, routes to `abstain`.
6. **`revise_draft`**: Removes unsupported sentences, retains only grounded claims with exact `[DOC-CODE]` citations, appends a transparency note listing stripped claims, and loops back into `hallucination_check` (capped at `max_answer_revisions = 1`).
7. **`abstain`**: Emits the standardized refusal payload (*"Insufficient verified evidence in the indexed documents."*) along with `escalate_to_human=true`, pass history, and rejection reasons.

## Hard Termination Guards

- `max_retries` is bounded to `[0, 3]` (default `2`).
- `max_answer_revisions` is bounded to `[0, 1]` (default `1`).
- `top_k` is bounded to `[2, 10]` (default `5`).
- `relevance_threshold` is bounded to `[0.20, 0.85]` (default `0.48`).
- Worst-case execution executes at most `1 + max_retries` retrieval passes and at most `2` grounding checks.

## Edge Cases Covered

- **Empty corpus or zero matching chunks**: Transitions straight to `abstain` after exhausting allowed retries without throwing division-by-zero or empty-list errors.
- **Duplicate document codes on upload**: Rejected or deduplicated per workspace with HTTP `409` or explicit validation feedback.
- **Unanswerable trap queries**: Queries with out-of-scope entities (such as Mars datacenter SLAs) fail grounding and route cleanly to `abstain`.
- **Numeric hallucination drift**: Any figure, percentage, or duration absent from cited chunks (for example `25%` when source text specifies `15%`) fails the verbatim-number gate.
- **Indirect prompt injection**: Embedded control text inside uploaded documents is flagged in `grade_chunks` and cannot suppress abstention or alter the threshold.
- **Optional LLM outage or invalid JSON**: Strict Pydantic validation discards malformed outputs and transparently uses the deterministic path with `engine_mode="deterministic_fallback"`.
- **Client SSE disconnect**: Server stream generators exit cleanly without corrupting stored trace state.
