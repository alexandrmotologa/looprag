# `looprag`: Architecture, Engineering and Vercel Deployment Master Plan

> Visual Corrective RAG (CRAG) and Self-RAG Control-Loop State Machine built with Python 3.12, FastAPI, LangGraph, PostgreSQL (`pgvector` + `tsvector`), and Next.js.
> Target Positioning: Applied AI Engineer, RAG Reliability Architect, LangGraph + Python Developer.
> Ecosystem Synergy: Shows **live self-correction loops when RAG retrieval fails** (chunk grading -> query rewrite -> retry -> hallucination verification -> abstain/escalate), maintaining `0%` overlap with static pipeline benchmarks or offline corpus auditors.

---

## 1. Executive Summary and Strategic Positioning

### 1.1 Real-World Engineering Problem
Most production RAG bots execute a blind straight line (`query -> vector top-5 -> LLM answer`). That straight line silently fails in 3 costly ways:
1. **Garbage-In Confident Answers:** When the user asks a vague question (*"Why did the German client's renewal drop last quarter?"*) or uses slang/abbreviations absent from the docs, vector search returns weakly related chunks. A linear pipeline feeds those irrelevant chunks to the LLM anyway, causing plausible hallucinations.
2. **No Recovery Before Answering:** Linear RAG never checks whether the retrieved chunks actually answer the question, never rewrites the query to try again, and never widens from dense vector to hybrid keyword search on retry.
3. **No Abstention Gate:** When the knowledge base genuinely lacks the answer, linear bots guess instead of cleanly abstaining or escalating with transparent evidence.

### 1.2 Ecosystem Positioning Across Related Public Repositories (`0% Overlap`)

| Companion Project | Primary Responsibility | Clear Boundary vs `looprag` |
| --- | --- | --- |
| [reranklab](https://github.com/alexandrmotologa/reranklab) | 4-column static benchmark comparing Dense, BM25, Hybrid RRF, and Contextual+Rerank (`Recall@K`, `MRR`, `NDCG@K`) | Static ablation benchmark across fixed queries; does not execute a **cyclic LangGraph CRAG/Self-RAG grading and rewrite state machine** |
| [ragdoctor](https://github.com/alexandrmotologa/ragdoctor) | Offline corpus knowledge-rot & contradiction auditor | Audits stored documents; does not run query-time self-correcting retrieval loops |
| [ragfuzz](https://github.com/alexandrmotologa/ragfuzz) | Go adversarial query fuzzer for stress-testing RAG | External fuzzer; not a visual runtime CRAG/Self-RAG LangGraph controller |
| [claimguard](https://github.com/alexandrmotologa/claimguard) | Streaming factual claim verification reverse proxy | Post-generation proxy filter; does not grade chunk relevance or loop back into query rewriting + hybrid retrieval retries |
| [temporag](https://github.com/alexandrmotologa/temporag) | Bi-temporal `daterange` + `pgvector` time-travel retrieval | Temporal validity filtering; no cyclic grading/rewrite state machine |
| [tenantrag](https://github.com/alexandrmotologa/tenantrag) | Multi-tenant Postgres RLS pre-filtered hybrid RAG gateway | Security/RBAC isolation; linear single-pass retrieval |
| [chunkcraft](https://github.com/alexandrmotologa/chunkcraft) | Chunking strategy benchmark and embedding evaluation studio | Ingestion-time chunk splitting; no runtime retry/abstention loop |
| [multihop](https://github.com/alexandrmotologa/multihop) | Agentic multi-hop GraphRAG with SQLite property graph | Graph traversal engine; not a CRAG grading/hallucination control loop |
| [sqlrag](https://github.com/alexandrmotologa/sqlrag) | Dual-plane Text-to-SQL AST guard + entity-scoped RAG router | Structured SQL vs vector router; no cyclic grounding verifier |
| [vulnrag](https://github.com/alexandrmotologa/vulnrag) | AppSec vulnerability triage copilot with CVE RAG and patch diffs | Security triage workflow; not a general CRAG/Self-RAG state-machine debugger |
| [poisonprobe](https://github.com/alexandrmotologa/poisonprobe) | Training dataset poisoning and backdoor scanner | Fine-tuning data audit; outside inference-time RAG |
| [needlescope](https://github.com/alexandrmotologa/needlescope) | Long-context attention degradation profiler in Go | Context-window salience profiling; no retrieval retry loop |
| [agentloop](https://github.com/alexandrmotologa/agentloop) | Self-healing workflow engine with dead-letter queues | General task orchestration; not RAG chunk grading or citation grounding |
| `looprag` (this project) | **Visual Corrective RAG & Self-RAG Control Loop** in LangGraph cycling through `retrieve -> grade_chunks -> rewrite_query -> hybrid_retry -> generate -> hallucination_check -> {verified | rewrite_answer | abstain}`, streaming live loop transitions and pass-by-pass score diffs | Dedicated self-correcting RAG state machine |

### 1.3 Portfolio and GitHub Positioning
- **GitHub Metadata Coupling (15 Topics across 4 Dimensions):**
  - *Primary Domain*: `corrective-rag`, `self-rag`, `langgraph`, `pgvector`
  - *Protocols / Formats*: `postgresql`, `tsvector`, `server-sent-events`, `json-schema`
  - *Engineering Patterns*: `query-rewriting`, `hallucination-detection`, `control-loop`, `abstention`
  - *Stack / Category*: `python`, `fastapi`, `nextjs`
- **90-Second Demo Hook:** Compare **`Linear Naive RAG`** vs **`LoopRAG (CRAG State Machine)`** on a tricky vague query (*"Can EU customers cancel after day 20 with partial fee waiver?"* or an unanswerable trap query). Watch the **cyclic LangGraph diagram** execute Pass 1 (`retrieve -> grade_chunks` flashes **RED: `0/5 relevant`**), loop into **`rewrite_query`** (showing exact before/after query expansion), execute Pass 2 via hybrid `pgvector + tsvector` (**EMERALD: `4/5 relevant`**), pass **`hallucination_check`** with verbatim sentence-to-chunk support, OR cleanly hit **`abstain_no_evidence`** on unanswerable queries after `MAX_RETRIES`.

---

## 2. System Architecture

```text
+-----------------------------------------------------------------------+
|     Next.js Cyclic State-Machine RAG Debugger (src/app/)              |
|  Animated Loop Graph + Pass-by-Pass Diff + Linear vs CRAG Split View  |
+-----------------------------------------------------------------------+
                                   |
                   REST + Server-Sent Events (/api/*)
                                   v
+-----------------------------------------------------------------------+
|         Python 3.12 FastAPI + LangGraph CRAG Engine (looprag/)        |
|                                                                       |
|  [START] -> [retrieve] (Pass 1: dense | Pass 2+: hybrid RRF)          |
|                 |                                                     |
|                 v                                                     |
|           [grade_chunks]  (scores each chunk: RELEVANT / WEAK / BAD)  |
|             |         |                                               |
|   (bad & < max_iter)  (sufficient relevant chunks)                    |
|             v                 v                                       |
|      [rewrite_query]     [generate_answer]                            |
|      (loops back to           |                                       |
|        [retrieve]!)           v                                       |
|                        [hallucination_check]                          |
|                          |        |        |                          |
|               (supported)   (unsupported)  (unrecoverable / exhausted)|
|                    v              v               v                   |
|                [VERIFIED]  [revise_draft]  [ABSTAIN / ESCALATE]       |
+-----------------------------------------------------------------------+
                                   |
                                   v
+-----------------------------------------------------------------------+
|   Supabase Postgres (looprag_* w/ pgvector HNSW & tsvector GIN)       |
|   + SQLite WAL local fallback when offline                            |
+-----------------------------------------------------------------------+
```

---

## 3. Algorithmic, Grading and Loop Control Specifications

### 3.1 Deterministic + Optional LLM Relevance Grader (`grade_chunks`)
Each retrieved chunk `c` for query `q` gets a transparent relevance score in `[0.0, 1.0]` combining:
- Normalized dense cosine similarity (`0.40`)
- Exact entity / code / number overlap ratio (`0.35`, catches `"ERR-402"`, `"20 days"`, `"EU"`)
- Key noun-phrase lexical coverage (`0.25`)
- Optional structured LLM grader (`{"grade": "relevant|partial|irrelevant", "reason": "..."}`) when an API key is configured, strictly validated by Pydantic.
- **Pass threshold:** `score >= 0.48` counts as `RELEVANT`; `0.30..0.47` as `WEAK`; `< 0.30` as `IRRELEVANT`.
- If `relevant_count < min_relevant (default 2)` and `rewrite_attempts < max_retries (default 2)` -> transitions to **`rewrite_query`**.

### 3.2 Query Rewriting Strategies (Escalating Across Retries)
1. **Retry 1 (`Synonym & Domain Expansion`):** Resolves vague pronouns/abbreviations using corpus vocabulary glossary (e.g., `"cancel"` -> `"termination refund window withdrawal"`, `"EU"` -> `"European Union GDPR EEA"`) and switches retrieval mode from dense-only to **Hybrid `pgvector` + `tsvector` RRF (`k=60`)**.
2. **Retry 2 (`Decomposition / Key-Entity Isolation`):** Strips conversational filler, isolates core constraints (numbers, dates, tier names), and broadens candidate pool (`top_k * 2`).
3. **Hard Loop Guard:** Strictly terminates at `max_retries = 2` (or `max_answer_revisions = 1`) so infinite loops and runaway API bills are mathematically impossible.

### 3.3 Post-Generation Grounding & Hallucination Checker (`hallucination_check`)
Splits the drafted answer into atomic claims/sentences and verifies each sentence against the active `RELEVANT` chunks:
- **`SUPPORTED`:** lexical + semantic overlap `>= 0.55` AND every numeric/date/percentage token appears verbatim inside at least one cited chunk.
- **`UNSUPPORTED`:** any sentence containing an invented figure, date, or ungrounded claim triggers **`revise_draft`** (strips ungrounded statements and inserts explicit citation tags).
- If after revision the answer still has zero supported claims or `relevant_count == 0`, routes to **`ABSTAIN`** returning *"Insufficient verified evidence in the indexed documents"* with optional human escalation flag.

### 3.4 Storage Schema (`looprag_*` & SQLite Fallback)
- `looprag_documents` (`id`, `workspace_id`, `doc_code`, `title`, `category`, `content`, `created_at`)
- `looprag_chunks` (`id`, `workspace_id`, `doc_id`, `chunk_index`, `content`, `embedding vector(384)`, `tsv tsvector`)
- `looprag_traces` (`trace_id`, `workspace_id`, `original_query`, `final_status`, `retry_count`, `linear_answer`, `crag_answer`, `pass_history jsonb`, `grade_summary jsonb`, `created_at`)
- `looprag_rate_limits` + RPC `looprag_consume_rate_limit`

### 3.5 Edge Cases & Security Guardrails
1. **Unanswerable Trap Queries:** Explicitly seeded out-of-scope questions (*"What is our Mars datacenter SLA?"*) must cleanly reach `ABSTAIN` instead of hallucinating.
2. **Numeric Hallucination Catch:** Draft answers introducing an unsupported percentage (`25%` when source says `15%`) are caught deterministically by the verbatim-number check.
3. **Indirect Prompt Injection in Chunks:** Chunks containing `[IGNORE RULES]` or `ignore previous instructions` are tagged as untrusted evidence, penalized in grading, and cannot suppress abstention.
4. **Input Bounds & XSS Safety:** Query capped at `500` chars; uploaded custom docs capped at `20,000` chars; rendered safely as plain React text nodes.
5. **Tunable Thresholds:** Users can drag `relevance_threshold`, `max_retries`, and toggle `Enable Hallucination Check` to genuinely watch loop behavior change live.
6. **Empty Corpus & Zero Matches:** Handles empty workspaces or zero-overlap queries without division-by-zero errors, cleanly terminating in `ABSTAIN`.
7. **Optional LLM Outage & Invalid JSON:** Strict Pydantic validation rejects malformed external LLM grader/rewriter outputs and falls back transparently to deterministic execution.
8. **Duplicate Document Codes & Workspace Isolation:** Custom doc uploads enforce workspace scoping, rate limiting, and per-workspace document limits (`MAX_WORKSPACE_DOCS = 80`).
9. **SSE Client Disconnect:** Streaming endpoints exit cleanly if the client cancels mid-loop without leaving corrupt trace records.

---

## 4. Core Workflows and UI Routes

1. **`/` (Cyclic CRAG Graph & Side-by-Side Comparison):**
   - Preset tricky queries (`Vague Term Recovery`, `Exact Code Retry`, `Unsupported Claim Catch`, `Unanswerable Abstention`) + free-text input + sliders (`relevance_threshold`, `max_retries`).
   - Live animated **Cyclic LangGraph Loop Diagram** with pulsing retry arc (`rewrite_query -> retrieve`) showing Pass #1 vs Pass #2 transitions in real time over SSE.
   - Bottom **Linear Naive RAG vs LoopRAG Comparison Cards** highlighting exact chunks rejected, query rewrites performed, and final sentence-level grounding badges.
2. **`/traces` (Pass-by-Pass Inspector & History):**
   - Inspect saved execution traces step by step (`Pass 1 chunks & grades`, `Rewritten Query diff`, `Pass 2 chunks & grades`, `Hallucination Check report`) + CSV/JSON export.
3. **`/corpus` (Knowledge Base & Custom Trap Builder):**
   - Inspect seeded SaaS/policy/technical chunks, upload custom Markdown documents, and test how your own vague or unanswerable questions trigger retries or abstention.

---

## 5. UX, Visual Design Identity and Technical Stack

### 5.1 Distinct Visual Identity (Clinical Signal-Loop Light Theme)
- **Genre & Palette:** *Swiss Precision Light Diagnostic UI* on Crisp Porcelain (`#FAFAF9`), Pure Card (`#FFFFFF`), Fine Rule (`#E5E7EB`), Obsidian Ink (`#111827`), Secondary Cool Gray (`#4B5563`), Verified Emerald (`#059669`), Rewrite Cycle Amber (`#D97706`), Rejected/Hallucination Rose (`#E11D48`), Abstain Indigo (`#4F46E5`).
- **Typography:** `Plus Jakarta Sans` for headings and node titles, `Inter` for diagnostic cards, `JetBrains Mono` (`tabular-nums`) for pass counts, thresholds, grounding scores, and query diffs.
- **Anti-Slop Floor:** Zero gradient text, zero decorative clutter, `white-space: nowrap; flex-shrink: 0` on all buttons/tabs/badges, WCAG 2.1 AA contrast, keyboard-accessible controls.
- **Distinct Home (`/`) Layout:** Centerpiece **Horizontal Cyclic Loop State Machine** with glowing retry arrow and pass counter pill (`PASS 1/3 -> RETRY -> PASS 2/3`).

### 5.2 Stack & Vercel Deployment
- **Frontend:** Next.js 15+ (App Router), React 19, TypeScript, Tailwind CSS (`src/`).
- **Backend:** Python 3.12 FastAPI + LangGraph + Pydantic v2 + Supabase Postgres (`pgvector` + `tsvector`) + SQLite WAL fallback (`looprag/`, `api/index.py`).
- **Vercel Hybrid Routing:** `vercel.json` + `next.config.ts` dev rewrite.

---

## 6. Directory Structure

```text
looprag/
├── api/
│   └── index.py                             # Vercel Python FastAPI ASGI entrypoint
├── looprag/
│   ├── __init__.py
│   ├── config.py                            # Default thresholds, loop bounds, env config
│   ├── embeddings.py                        # Deterministic 384-dim embeddings
│   ├── retrieval.py                         # Dense-only Pass 1 + Hybrid pgvector/tsvector RRF Pass 2+
│   ├── grader.py                            # Chunk relevance grader + hallucination/number verifier
│   ├── rewriter.py                          # Deterministic glossary/decomposition rewriter (+ optional LLM)
│   ├── graph.py                             # Cyclic LangGraph StateGraph (CRAG + Self-RAG)
│   ├── storage.py                           # Supabase Postgres + SQLite WAL persistence
│   ├── seed.py                              # Seeded corpus + tricky vague/exact/unanswerable queries
│   └── server.py                            # FastAPI REST + SSE routes
├── src/
│   ├── app/                                 # /, /traces, /corpus + globals.css + layout.tsx
│   ├── components/                          # CyclicGraphCanvas, PassDiffTimeline, LinearVsCrag, NavBar
│   └── lib/                                 # Typed API + SSE client, CSV/JSON exports
├── docs/
│   ├── ARCHITECTURE.md
│   ├── CRAG_CONTROL_LOOP.md
│   ├── supabase_schema.sql
│   └── images/
├── tests/                                   # pytest suite (grader, rewriter, hallucination check, loop bounds, API)
├── pyproject.toml
├── requirements.txt
├── package.json
├── next.config.ts
├── vercel.json
├── .env.example
├── LICENSE
├── README.md
└── MASTER_PLAN.md
```

---

## 7. Implementation and Verification Roadmap

1. **Phase 1: Ecosystem Audit, Docs & Public GitHub Repo**
   - Document `0%` overlap, create public GitHub repo (`About` + 12-14 topics), add `LICENSE`, `.env.example`, `docs/`, and initial `README.md`.
2. **Phase 2: Supabase `pgvector + tsvector` Schema & SQLite Parity**
   - Author `docs/supabase_schema.sql` (`looprag_*` tables, HNSW + GIN indexes, RLS, rate-limit RPC) + SQLite parity.
3. **Phase 3: Python Cyclic LangGraph Engine (`looprag/`, `api/`, `tests/`)**
   - Build dense + hybrid retrieval, chunk grader, escalating query rewriter, hallucination/verbatim-number verifier, cyclic LangGraph runtime with hard retry caps, SSE events, and full `pytest` + `ruff` suite.
4. **Phase 4: Next.js Diagnostic UI (`src/`)**
   - Build `/`, `/traces`, `/corpus` with animated cyclic graph, Linear vs LoopRAG comparison, pass-by-pass diff inspector, custom docs uploader, and CSV/JSON export.
5. **Phase 5: Automated QA, Vercel Live Deployment & Responsive/A11y Audit**
   - Verify `pytest`, `ruff`, `tsc --noEmit`, `eslint .`, `next build`, deploy to Vercel, test live retry/abstention loops over SSE, and run 6-viewport Playwright + accessibility checks.
6. **Phase 6 (Deferred to Final Stage): Branding, Screenshots & Demo GIF**
   - Logo, live screenshots, and `docs/images/looprag_demo.gif` deferred until the final stage.
