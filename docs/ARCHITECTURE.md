# looprag Architecture

`looprag` is a self-correcting Retrieval-Augmented Generation (RAG) control plane that replaces blind single-pass vector lookup with a bounded cyclic state machine built on LangGraph.

## High-Level Topology

```text
Next.js 15 Diagnostic UI (/, /traces, /corpus)
  |
  | REST JSON + Server-Sent Events (/api/*)
  v
FastAPI + LangGraph Runtime (looprag/server.py, looprag/graph.py)
  |
  +-- Pass 1: Dense retrieval (cosine similarity on 384-dim vectors)
  +-- Node: grade_chunks (relevance scoring + indirect prompt-injection scan)
  +-- Edge: conditional retry when relevant_count < min_relevant and attempts < max_retries
  +-- Node: rewrite_query (Retry 1: glossary expansion; Retry 2: constraint decomposition)
  +-- Pass 2+: Hybrid RRF retrieval (dense cosine + lexical tsvector/BM25, k=60)
  +-- Node: generate_answer (extractive cited synthesis from verified chunks)
  +-- Node: hallucination_check (sentence-level support + verbatim numeric/date verification)
  +-- Terminal outcomes: verified | revised | abstain
  |
  v
Dual-Mode Persistence Layer (looprag/storage.py)
  +-- PostgreSQL with pgvector HNSW + tsvector GIN + fail-closed RLS
  +-- SQLite WAL local fallback with parity Okapi BM25 + cosine ranking
```

## Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `looprag/config.py` | Environment parsing, threshold bounds, loop safety caps, workspace validation |
| `looprag/models.py` | Pydantic v2 request/response schemas and SSE event envelopes |
| `looprag/embeddings.py` | Deterministic 384-dim normalized semantic hash embeddings with cosine similarity |
| `looprag/seed.py` | Realistic SaaS policy, security SLA, API error code, and billing corpus plus preset queries |
| `looprag/grader.py` | Chunk relevance grader, indirect prompt-injection detector, and sentence-level hallucination/number verifier |
| `looprag/rewriter.py` | Escalating deterministic query rewriter (glossary expansion, key-entity decomposition) with optional strict-schema LLM hook |
| `looprag/retrieval.py` | Dense Pass 1 and Hybrid RRF Pass 2+ ranking, Linear Naive RAG baseline runner |
| `looprag/graph.py` | Compiled LangGraph `StateGraph` with explicit cycle, hard iteration guards, and step trace emission |
| `looprag/storage.py` | Dual-mode Supabase PostgREST + SQLite WAL repository with workspace isolation and rate limiting |
| `looprag/server.py` | FastAPI REST and SSE endpoints with input validation, CORS allowlist, and security headers |
| `api/index.py` | Vercel Python ASGI wrapper restoring rewritten `/api/*` paths |

## Storage Isolation and Security

- Every table is prefixed with `looprag_` and scoped by `workspace_id` validated against `^[a-z0-9][a-z0-9_-]{3,63}$`.
- PostgreSQL Row-Level Security (RLS) reads `x-looprag-workspace-id` and `x-looprag-rl-bucket` from PostgREST `request.headers` using `SECURITY INVOKER` functions with fail-closed policies.
- Zero `SECURITY DEFINER` RPCs are defined.
- Rate limiting uses atomic fixed-window counters (`looprag_consume_rate_limit`) in Postgres and synchronized SQLite rows locally.
- Untrusted document chunks containing instruction-override patterns (`ignore previous instructions`, `[IGNORE RULES]`, `system prompt`) are flagged with `injection_detected=true` and excluded from high-trust grading bonuses without aborting execution.

## Vercel Hybrid Deployment

The frontend is built with Next.js 15 App Router (`src/`), while `/api/*` requests are routed to `api/index.py` through `vercel.json`. During local development, `next.config.ts` proxies `/api/*` to the local Uvicorn server on `http://127.0.0.1:8000`.
