# looprag

Visual Corrective RAG (CRAG) and Self-RAG cyclic state machine built with Python 3.12, FastAPI, LangGraph, PostgreSQL (`pgvector` + `tsvector`), and Next.js 15.

`looprag` runs a live self-correcting retrieval loop and compares it side by side against a Linear Naive RAG baseline. Every pass streams over Server-Sent Events (SSE) so you can watch chunk relevance grading, query rewriting, hybrid RRF retry, verbatim-number hallucination verification, revision, and abstention happen step by step.

## Key Capabilities

- **Cyclic LangGraph State Machine:** Executes `retrieve -> grade_chunks -> rewrite_query -> hybrid_retry -> generate_answer -> hallucination_check -> {verified | revised | abstain}` with hard loop guards (`max_retries <= 3`, `max_answer_revisions <= 1`).
- **Linear Naive RAG vs LoopRAG Split View:** Runs a single-pass dense vector baseline and the cyclic CRAG pipeline on the exact same query and corpus, surfacing rejected chunks, rewritten queries, and sentence-level grounding diffs.
- **Deterministic + Optional LLM Grading:** Scores every retrieved chunk with dense cosine similarity (`0.40`), exact code/number/entity overlap (`0.35`), and lexical coverage (`0.25`). Optional Gemini or OpenAI calls are strictly validated with Pydantic and fall back cleanly to deterministic execution when no API key is set.
- **Escalating Query Rewriter:** Pass 1 uses dense-only vector search. Retry 1 expands vague terminology and switches to Hybrid `pgvector` + `tsvector` Reciprocal Rank Fusion (`k=60`). Retry 2 strips filler and isolates exact entities, codes, and numeric constraints with an expanded candidate pool.
- **Verbatim-Number Hallucination Gate:** Splits drafted answers into sentences and checks both lexical overlap and verbatim presence of every number, percentage, currency amount, and error code inside cited chunks. Unsupported sentences trigger `revise_draft` or `abstain`.
- **Prompt-Injection Awareness:** Detects indirect prompt-injection payloads inside document chunks, flags them as untrusted evidence, and prevents them from inflating relevance scores.
- **Dual-Mode Storage:** Supports PostgreSQL (`pgvector` HNSW + `tsvector` GIN + fail-closed workspace RLS) and zero-setup SQLite WAL with Okapi BM25 parity when running offline.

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
npm install
npm run dev
```

Open `http://localhost:3000`. The UI runs cleanly offline using SQLite WAL (`.looprag/looprag.db`) with realistic seeded SaaS policy, billing, GDPR, and engineering incident documents.

## Running Tests and Checks

```bash
pytest
ruff check .
npm run typecheck
npm run lint
npm run build
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [CRAG Control Loop Specification](docs/CRAG_CONTROL_LOOP.md)
- [PostgreSQL Schema](docs/supabase_schema.sql)
- [Master Plan](MASTER_PLAN.md)

## License

MIT. See [LICENSE](LICENSE).
