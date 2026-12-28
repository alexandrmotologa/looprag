<p align="center">
  <img src="docs/images/logo.png?raw=true" alt="looprag Fox Mascot Logo" width="130" style="border-radius: 24px;" />
</p>

<h1 align="center">looprag</h1>

<p align="center">
  <a href="https://looprag.vercel.app"><img src="https://img.shields.io/badge/Live-looprag.vercel.app-059669?style=flat-square" alt="Live Demo" /></a>
  <a href="https://github.com/alexandrmotologa/looprag/actions/workflows/ci.yml"><img src="https://github.com/alexandrmotologa/looprag/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/Python-3.12-1d4ed8?style=flat-square" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/LangGraph-Cyclic%20CRAG-d97706?style=flat-square" alt="LangGraph Cyclic CRAG" />
  <img src="https://img.shields.io/badge/PostgreSQL-pgvector%20%2B%20tsvector-334155?style=flat-square" alt="pgvector and tsvector" />
  <img src="https://img.shields.io/badge/Next.js-15-0f172a?style=flat-square" alt="Next.js 15" />
  <img src="https://img.shields.io/badge/License-MIT-4b5563?style=flat-square" alt="MIT License" />
</p>

<p align="center">
  Visual Corrective RAG (CRAG) and Self-RAG cyclic state machine built with Python 3.12, FastAPI, LangGraph, PostgreSQL (<code>pgvector</code> + <code>tsvector</code>), and Next.js 15.
</p>

`looprag` runs a live self-correcting retrieval loop and compares it side by side against a blind Linear Naive RAG baseline. Every node transition streams over Server-Sent Events (SSE) so you can inspect chunk relevance grading, query rewriting, hybrid RRF retry, verbatim-number hallucination checks, draft revision, and abstention step by step.

<p align="center">
  <img src="docs/images/looprag_demo.gif?raw=true" alt="looprag live cyclic control-loop demo GIF" width="960" />
</p>

## Live Screenshots

| Cyclic Loop Recovery (`VERIFIED`) | Pass-by-Pass Rewrite Diff |
| --- | --- |
| ![Studio Verified](docs/images/looprag_studio_verified.png) | ![Pass-by-Pass Diff](docs/images/looprag_studio_pass_diff.png) |

| Numeric Drift Catch (`REVISED`) | Unanswerable Trap (`ABSTAIN`) |
| --- | --- |
| ![Hallucination Catch](docs/images/looprag_hallucination_catch.png) | ![Abstention Gate](docs/images/looprag_abstain.png) |

| Execution Traces (`/traces`) | Corpus & Injection Guard (`/corpus`) |
| --- | --- |
| ![Traces Page](docs/images/looprag_traces.png) | ![Corpus Page](docs/images/looprag_corpus.png) |

## Key Capabilities

- **Cyclic LangGraph State Machine:** Executes `retrieve -> grade_chunks -> rewrite_query -> retrieve (hybrid RRF) -> generate_answer -> hallucination_check -> {revise_draft | verified | revised | abstain}` with hard loop guards (`max_retries <= 3`, `max_answer_revisions <= 1`).
- **Linear Naive RAG vs LoopRAG Split View:** Runs a single-pass dense baseline and the cyclic CRAG pipeline on the same query and corpus, highlighting rejected chunks, rewritten queries, and sentence-level grounding diffs.
- **Deterministic + Optional LLM Grading:** Scores every retrieved chunk with normalized dense cosine similarity (`0.40`), coverage-gated exact entity/code/number overlap (`0.35`), and lexical coverage (`0.25`). Optional Gemini or OpenAI responses are strictly validated with Pydantic and fall back to deterministic mode whenever no key is configured or an external call fails.
- **Escalating Query Rewriter & OR-Joined Hybrid RRF:** Pass 1 uses dense-only vector search. Retry 1 expands vague terms and acronyms using a domain glossary and switches to Hybrid `pgvector` + `tsvector` RRF (`k=60`) with OR-joined lexemes so synonym expansion lifts lexical recall instead of AND-filtering out chunks. Retry 2 strips filler and isolates core constraints with a wider candidate pool.
- **Verbatim-Number Hallucination Gate:** Splits drafted answers into sentences and checks both lexical overlap (`>= 0.50`) and word-boundary verbatim matches for every number, percentage, duration, and error code (`"5%"` cannot match `"15%"`). Unsupported claims route to `revise_draft` or `abstain`.
- **Prompt-Injection Awareness:** Detects indirect prompt-injection patterns (`[IGNORE RULES]`, `ignore previous instructions`, system-prompt overrides), flags chunks as untrusted, and penalizes their relevance score below the gate.
- **Dual-Mode Storage & Fail-Closed Security:** Runs on PostgreSQL (`pgvector` HNSW + `tsvector` GIN + `SECURITY INVOKER` RLS with zero `SECURITY DEFINER` RPCs) or offline SQLite WAL with Okapi BM25 parity. Includes read-only `/api/health`, proxy-safe rate limiting, rollback on partial document writes, CSP headers, and CSV formula-injection neutralization (`CWE-1236`).

## Mascot Identity

`looprag` uses a geometric low-poly fox framed inside a hexagonal signal-loop gateway. The alert ears and focused emerald optics represent vigilant chunk grading, while the twin emerald and amber return arcs represent bounded recovery loops back into hybrid search and verification.

## Ecosystem Positioning (`0%` Overlap)

| Companion Repository | Primary Responsibility | Boundary vs `looprag` |
| --- | --- | --- |
| [reranklab](https://github.com/alexandrmotologa/reranklab) | 4-column static benchmark for Dense, BM25, Hybrid RRF, and Contextual+Rerank (`Recall@K`, `MRR`, `NDCG@K`) | Static ablation benchmark across fixed queries; no cyclic LangGraph CRAG/Self-RAG loop |
| [ragdoctor](https://github.com/alexandrmotologa/ragdoctor) | Offline corpus knowledge-rot and contradiction auditor | Audits stored documents; does not run query-time self-correcting retrieval loops |
| [ragfuzz](https://github.com/alexandrmotologa/ragfuzz) | Adversarial query fuzzer in Go for stress-testing RAG | External fuzzer; not a runtime CRAG/Self-RAG controller |
| [claimguard](https://github.com/alexandrmotologa/claimguard) | Streaming factual claim verification reverse proxy | Post-generation proxy filter; does not grade chunks or loop back into query rewriting |
| [temporag](https://github.com/alexandrmotologa/temporag) | Bi-temporal `daterange` + `pgvector` time-travel retrieval | Temporal validity filtering; no cyclic grading/rewrite state machine |
| [tenantrag](https://github.com/alexandrmotologa/tenantrag) | Multi-tenant Postgres RLS pre-filtered hybrid RAG gateway | Security/RBAC isolation; linear single-pass retrieval |
| [chunkcraft](https://github.com/alexandrmotologa/chunkcraft) | Chunking strategy benchmark and embedding evaluation studio | Ingestion-time chunk splitting; no runtime retry/abstention loop |
| [multihop](https://github.com/alexandrmotologa/multihop) | Agentic multi-hop GraphRAG with SQLite property graph | Graph traversal engine; not a CRAG grading/hallucination control loop |
| [sqlrag](https://github.com/alexandrmotologa/sqlrag) | Dual-plane Text-to-SQL AST guard + entity-scoped RAG router | Structured SQL vs vector router; no cyclic grounding verifier |
| [vulnrag](https://github.com/alexandrmotologa/vulnrag) | AppSec vulnerability triage copilot with CVE RAG and patch diffs | Security triage workflow; not a general CRAG/Self-RAG state-machine debugger |
| [poisonprobe](https://github.com/alexandrmotologa/poisonprobe) | Training dataset poisoning and backdoor scanner | Fine-tuning data audit; outside inference-time RAG |
| [needlescope](https://github.com/alexandrmotologa/needlescope) | Long-context attention degradation profiler in Go | Context-window salience profiling; no retrieval retry loop |
| [agentloop](https://github.com/alexandrmotologa/agentloop) | Self-healing workflow engine with dead-letter queues | General task orchestration; not RAG chunk grading or citation grounding |
| `looprag` (this repo) | Cyclic CRAG/Self-RAG LangGraph controller with SSE tracing | Dedicated runtime self-correcting retrieval, rewriting, verification, and abstention |

## Quick Start (Local)

### 1. Backend (Python 3.12 + FastAPI + LangGraph)

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn looprag.server:app --reload --port 8000
```

### 2. Frontend (Next.js 15 + React 19)

```bash
npm ci
npm run dev
```

Open `http://localhost:3000`. Without Supabase environment variables, the app runs offline on SQLite WAL (`.looprag/looprag.db`) with realistic seeded SaaS policy, GDPR, billing, and incident runbook documents.

## Running Tests and Checks

```bash
pytest
ruff check .
npm run typecheck
npm run lint
npm run build
```

## Rollback and Recovery

- **Frontend / API (Vercel):** Roll back instantly to any previous `READY` deployment in the Vercel dashboard or via `vercel rollback <deployment-url>`.
- **Database schema:** All schema files in `docs/supabase_schema.sql` are additive and isolated under the `looprag_` prefix (`CREATE TABLE IF NOT EXISTS`, `CREATE OR REPLACE FUNCTION`), so reverting application code never breaks other tables.

## Documentation

- [Documentation Index](docs/INDEX.md)
- [Architecture](docs/ARCHITECTURE.md)
- [CRAG Control Loop Specification](docs/CRAG_CONTROL_LOOP.md)
- [PostgreSQL Schema](docs/supabase_schema.sql)
- [Master Plan](MASTER_PLAN.md)

## License

MIT. See [LICENSE](LICENSE).
