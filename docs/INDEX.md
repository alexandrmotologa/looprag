# looprag Documentation Index

- [Architecture](ARCHITECTURE.md): High-level topology, module responsibilities, storage isolation, and Vercel hybrid routing.
- [CRAG Control Loop Specification](CRAG_CONTROL_LOOP.md): Mathematical grading weights, escalating rewrite strategies, verbatim-number hallucination verification, hard loop caps, and edge cases.
- [PostgreSQL Schema](supabase_schema.sql): Isolated `looprag_*` tables, `pgvector(384)` HNSW and `tsvector` GIN indexes, OR-joined `tsquery` hybrid RRF RPC, atomic rate limiter, and fail-closed `SECURITY INVOKER` RLS policies.
- [Master Plan](../MASTER_PLAN.md): Strategic positioning, ecosystem comparison, and implementation roadmap.
- [README](../README.md): Project overview, live demo media, quick start, tests, and deployment details.
