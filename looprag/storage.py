"""Dual-mode persistence layer: Supabase Postgres (pgvector + tsvector) and SQLite WAL fallback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import httpx

from looprag.config import DEFAULT_RRF_K, MAX_WORKSPACE_DOCS, Settings
from looprag.embeddings import embed_text, estimate_tokens, format_pgvector
from looprag.grader import detect_prompt_injection
from looprag.models import (
    ChunkRecord,
    DocumentCreateRequest,
    DocumentSummary,
    HallucinationReport,
    LinearBaselineResult,
    PassSnapshot,
    RetrievalMode,
    TraceRecord,
)
from looprag.retrieval import rank_dense_in_memory, rank_hybrid_rrf_in_memory
from looprag.seed import SEED_DOCUMENTS, build_seed_chunks_for_doc, chunk_document


class DuplicateDocCodeError(Exception):
    """Raised when a document code already exists in the workspace."""


class WorkspaceLimitError(Exception):
    """Raised when a workspace reaches MAX_WORKSPACE_DOCS."""


class StorageBackend(Protocol):
    backend_name: str
    lexical_engine: str

    async def ensure_seeded(self, workspace_id: str) -> None: ...

    async def retrieve_chunks(
        self,
        workspace_id: str,
        query: str,
        mode: RetrievalMode,
        top_k: int,
    ) -> list[ChunkRecord]: ...

    async def list_documents(self, workspace_id: str) -> list[DocumentSummary]: ...

    async def create_document(
        self,
        workspace_id: str,
        req: DocumentCreateRequest,
    ) -> tuple[DocumentSummary, int, list[str]]: ...

    async def delete_document(self, workspace_id: str, doc_id: str) -> bool: ...

    async def save_trace(self, trace: TraceRecord) -> None: ...

    async def list_traces(self, workspace_id: str, limit: int = 30) -> list[TraceRecord]: ...

    async def get_trace(self, workspace_id: str, trace_id: str) -> TraceRecord | None: ...

    async def delete_trace(self, workspace_id: str, trace_id: str) -> bool: ...

    async def counts(self, workspace_id: str) -> tuple[int, int, int]: ...

    async def consume_rate_limit(
        self,
        bucket_key: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int, int]: ...

    async def aclose(self) -> None: ...


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _normalize_doc_code(raw: str) -> str:
    return raw.strip().upper().replace(" ", "-")


class SQLiteStorage:
    """Zero-setup SQLite WAL storage mirroring the isolated looprag_* Postgres schema."""

    backend_name = "sqlite_wal"
    lexical_engine = "okapi_bm25"

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS looprag_workspaces (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS looprag_documents (
                id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                doc_code TEXT NOT NULL,
                title TEXT NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                is_seeded INTEGER NOT NULL DEFAULT 0,
                is_custom INTEGER NOT NULL DEFAULT 0,
                has_injection_warning INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE (workspace_id, doc_code)
            );

            CREATE TABLE IF NOT EXISTS looprag_chunks (
                id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                doc_id TEXT NOT NULL REFERENCES looprag_documents(id) ON DELETE CASCADE,
                doc_code TEXT NOT NULL,
                doc_title TEXT NOT NULL,
                category TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                token_count INTEGER NOT NULL DEFAULT 0,
                is_seeded INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE (workspace_id, doc_id, chunk_index)
            );

            CREATE TABLE IF NOT EXISTS looprag_traces (
                trace_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                original_query TEXT NOT NULL,
                preset_key TEXT,
                final_status TEXT NOT NULL,
                engine_mode TEXT NOT NULL,
                retry_count INTEGER NOT NULL,
                revision_count INTEGER NOT NULL,
                relevance_threshold REAL NOT NULL,
                max_retries INTEGER NOT NULL,
                hallucination_check_enabled INTEGER NOT NULL,
                linear_answer TEXT NOT NULL,
                crag_answer TEXT NOT NULL,
                linear_summary_json TEXT NOT NULL,
                pass_history_json TEXT NOT NULL,
                grade_summary_json TEXT NOT NULL,
                hallucination_report_json TEXT NOT NULL,
                node_sequence_json TEXT NOT NULL,
                escalate_to_human INTEGER NOT NULL,
                latency_ms INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS looprag_rate_limits (
                bucket_key TEXT PRIMARY KEY,
                window_start REAL NOT NULL,
                request_count INTEGER NOT NULL
            );
            """
        )
        self._conn.commit()

    async def ensure_seeded(self, workspace_id: str) -> None:
        now = _now_iso()
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM looprag_workspaces WHERE id = ?",
                (workspace_id,),
            ).fetchone()
            if row is not None:
                self._conn.execute(
                    "UPDATE looprag_workspaces SET last_seen_at = ? WHERE id = ?",
                    (now, workspace_id),
                )
                self._conn.commit()
                return

            self._conn.execute(
                "INSERT INTO looprag_workspaces (id, created_at, last_seen_at) VALUES (?, ?, ?)",
                (workspace_id, now, now),
            )
            for doc in SEED_DOCUMENTS:
                doc_id = f"{workspace_id}_{doc['doc_code'].lower()}"
                has_inj = 1 if detect_prompt_injection(doc["content"]) else 0
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO looprag_documents
                    (id, workspace_id, doc_code, title, category, content, is_seeded, is_custom, has_injection_warning, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, 0, ?, ?)
                    """,
                    (
                        doc_id,
                        workspace_id,
                        doc["doc_code"],
                        doc["title"],
                        doc["category"],
                        doc["content"],
                        has_inj,
                        now,
                    ),
                )
                for ch in build_seed_chunks_for_doc(doc_id, doc):
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO looprag_chunks
                        (id, workspace_id, doc_id, doc_code, doc_title, category, chunk_index, content, token_count, is_seeded, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                        """,
                        (
                            ch["id"],
                            workspace_id,
                            ch["doc_id"],
                            ch["doc_code"],
                            ch["doc_title"],
                            ch["category"],
                            ch["chunk_index"],
                            ch["content"],
                            ch["token_count"],
                            now,
                        ),
                    )
            self._conn.commit()

    def _load_chunks(self, workspace_id: str) -> list[ChunkRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, doc_id, doc_code, doc_title, category, chunk_index, content, token_count, is_seeded
                FROM looprag_chunks
                WHERE workspace_id = ?
                ORDER BY doc_code ASC, chunk_index ASC
                """,
                (workspace_id,),
            ).fetchall()
        return [
            ChunkRecord(
                id=r["id"],
                doc_id=r["doc_id"],
                doc_code=r["doc_code"],
                doc_title=r["doc_title"],
                category=r["category"],
                chunk_index=r["chunk_index"],
                content=r["content"],
                token_count=r["token_count"],
                is_seeded=bool(r["is_seeded"]),
            )
            for r in rows
        ]

    async def retrieve_chunks(
        self,
        workspace_id: str,
        query: str,
        mode: RetrievalMode,
        top_k: int,
    ) -> list[ChunkRecord]:
        await self.ensure_seeded(workspace_id)
        chunks = self._load_chunks(workspace_id)
        if mode == "dense_only":
            return rank_dense_in_memory(query, chunks, top_k)
        return rank_hybrid_rrf_in_memory(query, chunks, top_k, rrf_k=DEFAULT_RRF_K)

    async def list_documents(self, workspace_id: str) -> list[DocumentSummary]:
        await self.ensure_seeded(workspace_id)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT d.*, COUNT(c.id) AS chunk_count
                FROM looprag_documents d
                LEFT JOIN looprag_chunks c ON c.doc_id = d.id
                WHERE d.workspace_id = ?
                GROUP BY d.id
                ORDER BY d.is_custom DESC, d.doc_code ASC
                """,
                (workspace_id,),
            ).fetchall()
        return [
            DocumentSummary(
                id=r["id"],
                doc_code=r["doc_code"],
                title=r["title"],
                category=r["category"],
                content=r["content"],
                chunk_count=int(r["chunk_count"]),
                is_seeded=bool(r["is_seeded"]),
                is_custom=bool(r["is_custom"]),
                has_injection_warning=bool(r["has_injection_warning"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    async def create_document(
        self,
        workspace_id: str,
        req: DocumentCreateRequest,
    ) -> tuple[DocumentSummary, int, list[str]]:
        await self.ensure_seeded(workspace_id)
        doc_code = _normalize_doc_code(req.doc_code)
        now = _now_iso()
        signals = detect_prompt_injection(req.content)
        chunks = chunk_document(req.content)
        if not chunks:
            chunks = [req.content.strip()]

        with self._lock:
            count_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM looprag_documents WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchone()
            if int(count_row["cnt"]) >= MAX_WORKSPACE_DOCS:
                raise WorkspaceLimitError(f"Workspace document limit ({MAX_WORKSPACE_DOCS}) reached.")

            dup = self._conn.execute(
                "SELECT id FROM looprag_documents WHERE workspace_id = ? AND doc_code = ?",
                (workspace_id, doc_code),
            ).fetchone()
            if dup is not None:
                raise DuplicateDocCodeError(f"Document code '{doc_code}' already exists.")

            doc_id = f"{workspace_id}_{uuid.uuid4().hex[:10]}"
            self._conn.execute(
                """
                INSERT INTO looprag_documents
                (id, workspace_id, doc_code, title, category, content, is_seeded, is_custom, has_injection_warning, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, 1, ?, ?)
                """,
                (
                    doc_id,
                    workspace_id,
                    doc_code,
                    req.title.strip(),
                    req.category.strip(),
                    req.content.strip(),
                    1 if signals else 0,
                    now,
                ),
            )
            for idx, text in enumerate(chunks):
                self._conn.execute(
                    """
                    INSERT INTO looprag_chunks
                    (id, workspace_id, doc_id, doc_code, doc_title, category, chunk_index, content, token_count, is_seeded, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        f"{doc_id}_c{idx}",
                        workspace_id,
                        doc_id,
                        doc_code,
                        req.title.strip(),
                        req.category.strip(),
                        idx,
                        text,
                        estimate_tokens(text),
                        now,
                    ),
                )
            self._conn.commit()

        summary = DocumentSummary(
            id=doc_id,
            doc_code=doc_code,
            title=req.title.strip(),
            category=req.category.strip(),
            content=req.content.strip(),
            chunk_count=len(chunks),
            is_seeded=False,
            is_custom=True,
            has_injection_warning=bool(signals),
            created_at=now,
        )
        return summary, len(chunks), signals

    async def delete_document(self, workspace_id: str, doc_id: str) -> bool:
        await self.ensure_seeded(workspace_id)
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM looprag_documents WHERE workspace_id = ? AND id = ?",
                (workspace_id, doc_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    async def save_trace(self, trace: TraceRecord) -> None:
        await self.ensure_seeded(trace.workspace_id)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO looprag_traces (
                    trace_id, workspace_id, original_query, preset_key, final_status,
                    engine_mode, retry_count, revision_count, relevance_threshold, max_retries,
                    hallucination_check_enabled, linear_answer, crag_answer,
                    linear_summary_json, pass_history_json, grade_summary_json,
                    hallucination_report_json, node_sequence_json, escalate_to_human,
                    latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.trace_id,
                    trace.workspace_id,
                    trace.original_query,
                    trace.preset_key,
                    trace.final_status,
                    trace.engine_mode,
                    trace.retry_count,
                    trace.revision_count,
                    trace.relevance_threshold,
                    trace.max_retries,
                    1 if trace.hallucination_check_enabled else 0,
                    trace.linear_answer,
                    trace.crag_answer,
                    trace.linear_summary.model_dump_json(),
                    json.dumps([p.model_dump() for p in trace.pass_history]),
                    json.dumps(trace.grade_summary),
                    trace.hallucination_report.model_dump_json(),
                    json.dumps(trace.node_sequence),
                    1 if trace.escalate_to_human else 0,
                    trace.latency_ms,
                    trace.created_at,
                ),
            )
            self._conn.commit()

    def _row_to_trace(self, r: sqlite3.Row) -> TraceRecord:
        return TraceRecord(
            trace_id=r["trace_id"],
            workspace_id=r["workspace_id"],
            original_query=r["original_query"],
            preset_key=r["preset_key"],
            final_status=r["final_status"],
            engine_mode=r["engine_mode"],
            retry_count=r["retry_count"],
            revision_count=r["revision_count"],
            relevance_threshold=r["relevance_threshold"],
            max_retries=r["max_retries"],
            hallucination_check_enabled=bool(r["hallucination_check_enabled"]),
            linear_answer=r["linear_answer"],
            crag_answer=r["crag_answer"],
            linear_summary=LinearBaselineResult.model_validate_json(r["linear_summary_json"]),
            pass_history=[PassSnapshot.model_validate(item) for item in json.loads(r["pass_history_json"])],
            grade_summary=json.loads(r["grade_summary_json"]),
            hallucination_report=HallucinationReport.model_validate_json(r["hallucination_report_json"]),
            node_sequence=json.loads(r["node_sequence_json"]),
            escalate_to_human=bool(r["escalate_to_human"]),
            latency_ms=r["latency_ms"],
            created_at=r["created_at"],
        )

    async def list_traces(self, workspace_id: str, limit: int = 30) -> list[TraceRecord]:
        await self.ensure_seeded(workspace_id)
        safe_limit = max(1, min(100, limit))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM looprag_traces
                WHERE workspace_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (workspace_id, safe_limit),
            ).fetchall()
        return [self._row_to_trace(r) for r in rows]

    async def get_trace(self, workspace_id: str, trace_id: str) -> TraceRecord | None:
        await self.ensure_seeded(workspace_id)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM looprag_traces WHERE workspace_id = ? AND trace_id = ?",
                (workspace_id, trace_id),
            ).fetchone()
        return self._row_to_trace(row) if row is not None else None

    async def delete_trace(self, workspace_id: str, trace_id: str) -> bool:
        await self.ensure_seeded(workspace_id)
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM looprag_traces WHERE workspace_id = ? AND trace_id = ?",
                (workspace_id, trace_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    async def counts(self, workspace_id: str) -> tuple[int, int, int]:
        """Read-only workspace counts; must never auto-seed arbitrary workspaces."""
        with self._lock:
            d = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS c FROM looprag_documents WHERE workspace_id = ?",
                    (workspace_id,),
                ).fetchone()["c"]
            )
            c = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS c FROM looprag_chunks WHERE workspace_id = ?",
                    (workspace_id,),
                ).fetchone()["c"]
            )
            t = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS c FROM looprag_traces WHERE workspace_id = ?",
                    (workspace_id,),
                ).fetchone()["c"]
            )
        return d, c, t

    async def consume_rate_limit(
        self,
        bucket_key: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int, int]:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT window_start, request_count FROM looprag_rate_limits WHERE bucket_key = ?",
                (bucket_key,),
            ).fetchone()
            if row is None or (now - float(row["window_start"])) >= window_seconds:
                self._conn.execute(
                    "INSERT OR REPLACE INTO looprag_rate_limits (bucket_key, window_start, request_count) VALUES (?, ?, 1)",
                    (bucket_key, now),
                )
                self._conn.commit()
                return True, max(0, limit - 1), 0

            new_count = int(row["request_count"]) + 1
            self._conn.execute(
                "UPDATE looprag_rate_limits SET request_count = ? WHERE bucket_key = ?",
                (new_count, bucket_key),
            )
            self._conn.commit()
            if new_count > limit:
                retry_after = max(1, int(window_seconds - (now - float(row["window_start"]))))
                return False, 0, retry_after
            return True, max(0, limit - new_count), 0

    async def aclose(self) -> None:
        with self._lock:
            self._conn.close()


class SupabaseStorage:
    """PostgreSQL PostgREST storage using pgvector HNSW, tsvector GIN, and fail-closed RLS."""

    backend_name = "supabase_pgvector"
    lexical_engine = "postgres_tsvector_rrf"

    def __init__(self, url: str, anon_key: str) -> None:
        self._base = f"{url.rstrip('/')}/rest/v1"
        self._anon_key = anon_key
        self._client = httpx.AsyncClient(timeout=15.0)
        self._seeded_cache: set[str] = set()

    def _headers(self, workspace_id: str | None = None, rl_bucket: str | None = None) -> dict[str, str]:
        headers = {
            "apikey": self._anon_key,
            "Authorization": f"Bearer {self._anon_key}",
            "Content-Type": "application/json",
        }
        if workspace_id:
            headers["x-looprag-workspace-id"] = workspace_id
        if rl_bucket:
            headers["x-looprag-rl-bucket"] = rl_bucket
        return headers

    async def ensure_seeded(self, workspace_id: str) -> None:
        if workspace_id in self._seeded_cache:
            return
        headers = self._headers(workspace_id)
        resp = await self._client.get(
            f"{self._base}/looprag_workspaces",
            params={"select": "id", "id": f"eq.{workspace_id}"},
            headers=headers,
        )
        resp.raise_for_status()
        rows = resp.json()
        if rows:
            self._seeded_cache.add(workspace_id)
            return

        now = _now_iso()
        ws_resp = await self._client.post(
            f"{self._base}/looprag_workspaces",
            headers={**headers, "Prefer": "resolution=ignore-duplicates"},
            json={"id": workspace_id, "created_at": now, "last_seen_at": now},
        )
        ws_resp.raise_for_status()

        doc_payloads: list[dict[str, Any]] = []
        chunk_payloads: list[dict[str, Any]] = []
        for doc in SEED_DOCUMENTS:
            doc_id = f"{workspace_id}_{doc['doc_code'].lower()}"
            doc_payloads.append(
                {
                    "id": doc_id,
                    "workspace_id": workspace_id,
                    "doc_code": doc["doc_code"],
                    "title": doc["title"],
                    "category": doc["category"],
                    "content": doc["content"],
                    "is_seeded": True,
                    "is_custom": False,
                    "has_injection_warning": bool(detect_prompt_injection(doc["content"])),
                }
            )
            for ch in build_seed_chunks_for_doc(doc_id, doc):
                vec = embed_text(f"{ch['doc_title']} {ch['content']}")
                chunk_payloads.append(
                    {
                        "id": ch["id"],
                        "workspace_id": workspace_id,
                        "doc_id": ch["doc_id"],
                        "doc_code": ch["doc_code"],
                        "doc_title": ch["doc_title"],
                        "category": ch["category"],
                        "chunk_index": ch["chunk_index"],
                        "content": ch["content"],
                        "token_count": ch["token_count"],
                        "embedding": format_pgvector(vec),
                        "is_seeded": True,
                    }
                )

        d_resp = await self._client.post(
            f"{self._base}/looprag_documents",
            headers={**headers, "Prefer": "resolution=ignore-duplicates"},
            json=doc_payloads,
        )
        d_resp.raise_for_status()

        c_resp = await self._client.post(
            f"{self._base}/looprag_chunks",
            headers={**headers, "Prefer": "resolution=ignore-duplicates"},
            json=chunk_payloads,
        )
        c_resp.raise_for_status()
        self._seeded_cache.add(workspace_id)

    async def retrieve_chunks(
        self,
        workspace_id: str,
        query: str,
        mode: RetrievalMode,
        top_k: int,
    ) -> list[ChunkRecord]:
        await self.ensure_seeded(workspace_id)
        q_vec = format_pgvector(embed_text(query))
        headers = self._headers(workspace_id)
        if mode == "dense_only":
            resp = await self._client.post(
                f"{self._base}/rpc/looprag_dense_search",
                headers=headers,
                json={"p_query_embedding": q_vec, "p_limit": top_k},
            )
        else:
            resp = await self._client.post(
                f"{self._base}/rpc/looprag_hybrid_search",
                headers=headers,
                json={
                    "p_query_text": query,
                    "p_query_embedding": q_vec,
                    "p_limit": top_k,
                    "p_rrf_k": DEFAULT_RRF_K,
                },
            )
        resp.raise_for_status()
        rows = resp.json()
        return [
            ChunkRecord(
                id=r["id"],
                doc_id=r["doc_id"],
                doc_code=r["doc_code"],
                doc_title=r["doc_title"],
                category=r["category"],
                chunk_index=int(r["chunk_index"]),
                content=r["content"],
                token_count=int(r.get("token_count", 0)),
                vector_score=float(r.get("vector_score", 0.0)),
                lexical_score=float(r.get("lexical_score", 0.0)),
                rrf_score=float(r.get("rrf_score", 0.0)),
            )
            for r in rows
        ]

    async def list_documents(self, workspace_id: str) -> list[DocumentSummary]:
        await self.ensure_seeded(workspace_id)
        headers = self._headers(workspace_id)
        d_resp = await self._client.get(
            f"{self._base}/looprag_documents",
            params={
                "select": "*,looprag_chunks(count)",
                "order": "is_custom.desc,doc_code.asc",
            },
            headers=headers,
        )
        d_resp.raise_for_status()

        summaries: list[DocumentSummary] = []
        for r in d_resp.json():
            agg = r.get("looprag_chunks") or []
            chunk_count = int(agg[0].get("count", 0)) if agg and isinstance(agg[0], dict) else 0
            summaries.append(
                DocumentSummary(
                    id=r["id"],
                    doc_code=r["doc_code"],
                    title=r["title"],
                    category=r["category"],
                    content=r["content"],
                    chunk_count=chunk_count,
                    is_seeded=bool(r["is_seeded"]),
                    is_custom=bool(r["is_custom"]),
                    has_injection_warning=bool(r.get("has_injection_warning", False)),
                    created_at=r["created_at"],
                )
            )
        return summaries

    async def create_document(
        self,
        workspace_id: str,
        req: DocumentCreateRequest,
    ) -> tuple[DocumentSummary, int, list[str]]:
        await self.ensure_seeded(workspace_id)
        existing = await self.list_documents(workspace_id)
        if len(existing) >= MAX_WORKSPACE_DOCS:
            raise WorkspaceLimitError(f"Workspace document limit ({MAX_WORKSPACE_DOCS}) reached.")
        doc_code = _normalize_doc_code(req.doc_code)
        if any(d.doc_code == doc_code for d in existing):
            raise DuplicateDocCodeError(f"Document code '{doc_code}' already exists.")

        doc_id = f"{workspace_id}_{uuid.uuid4().hex[:10]}"
        signals = detect_prompt_injection(req.content)
        chunks = chunk_document(req.content) or [req.content.strip()]
        now = _now_iso()
        headers = self._headers(workspace_id)

        d_resp = await self._client.post(
            f"{self._base}/looprag_documents",
            headers=headers,
            json={
                "id": doc_id,
                "workspace_id": workspace_id,
                "doc_code": doc_code,
                "title": req.title.strip(),
                "category": req.category.strip(),
                "content": req.content.strip(),
                "is_seeded": False,
                "is_custom": True,
                "has_injection_warning": bool(signals),
            },
        )
        if d_resp.status_code == 409:
            raise DuplicateDocCodeError(f"Document code '{doc_code}' already exists.")
        d_resp.raise_for_status()

        chunk_payloads = []
        for idx, text in enumerate(chunks):
            vec = embed_text(f"{req.title.strip()} {text}")
            chunk_payloads.append(
                {
                    "id": f"{doc_id}_c{idx}",
                    "workspace_id": workspace_id,
                    "doc_id": doc_id,
                    "doc_code": doc_code,
                    "doc_title": req.title.strip(),
                    "category": req.category.strip(),
                    "chunk_index": idx,
                    "content": text,
                    "token_count": estimate_tokens(text),
                    "embedding": format_pgvector(vec),
                    "is_seeded": False,
                }
            )
        try:
            c_resp = await self._client.post(
                f"{self._base}/looprag_chunks",
                headers=headers,
                json=chunk_payloads,
            )
            c_resp.raise_for_status()
        except Exception:
            # Roll back parent document row to avoid orphan 0-chunk records.
            try:
                await self._client.delete(
                    f"{self._base}/looprag_documents",
                    params={"id": f"eq.{doc_id}", "workspace_id": f"eq.{workspace_id}"},
                    headers=headers,
                )
            except Exception:
                pass
            raise

        summary = DocumentSummary(
            id=doc_id,
            doc_code=doc_code,
            title=req.title.strip(),
            category=req.category.strip(),
            content=req.content.strip(),
            chunk_count=len(chunks),
            is_seeded=False,
            is_custom=True,
            has_injection_warning=bool(signals),
            created_at=now,
        )
        return summary, len(chunks), signals

    async def delete_document(self, workspace_id: str, doc_id: str) -> bool:
        await self.ensure_seeded(workspace_id)
        resp = await self._client.delete(
            f"{self._base}/looprag_documents",
            params={"id": f"eq.{doc_id}", "workspace_id": f"eq.{workspace_id}"},
            headers={**self._headers(workspace_id), "Prefer": "return=representation"},
        )
        resp.raise_for_status()
        return len(resp.json()) > 0

    async def save_trace(self, trace: TraceRecord) -> None:
        await self.ensure_seeded(trace.workspace_id)
        payload = {
            "trace_id": trace.trace_id,
            "workspace_id": trace.workspace_id,
            "original_query": trace.original_query,
            "preset_key": trace.preset_key,
            "final_status": trace.final_status,
            "engine_mode": trace.engine_mode,
            "retry_count": trace.retry_count,
            "revision_count": trace.revision_count,
            "relevance_threshold": trace.relevance_threshold,
            "max_retries": trace.max_retries,
            "hallucination_check_enabled": trace.hallucination_check_enabled,
            "linear_answer": trace.linear_answer,
            "crag_answer": trace.crag_answer,
            "linear_summary": trace.linear_summary.model_dump(),
            "pass_history": [p.model_dump() for p in trace.pass_history],
            "grade_summary": {**trace.grade_summary, "node_sequence": trace.node_sequence},
            "hallucination_report": trace.hallucination_report.model_dump(),
            "escalate_to_human": trace.escalate_to_human,
            "latency_ms": trace.latency_ms,
        }
        resp = await self._client.post(
            f"{self._base}/looprag_traces",
            headers={**self._headers(trace.workspace_id), "Prefer": "resolution=merge-duplicates"},
            json=payload,
        )
        resp.raise_for_status()

    def _row_to_trace(self, r: dict[str, Any]) -> TraceRecord:
        gs = dict(r.get("grade_summary") or {})
        node_seq = gs.pop("node_sequence", [])
        return TraceRecord(
            trace_id=r["trace_id"],
            workspace_id=r["workspace_id"],
            original_query=r["original_query"],
            preset_key=r.get("preset_key"),
            final_status=r["final_status"],
            engine_mode=r.get("engine_mode", "deterministic"),
            retry_count=int(r.get("retry_count", 0)),
            revision_count=int(r.get("revision_count", 0)),
            relevance_threshold=float(r.get("relevance_threshold", 0.48)),
            max_retries=int(r.get("max_retries", 2)),
            hallucination_check_enabled=bool(r.get("hallucination_check_enabled", True)),
            linear_answer=r.get("linear_answer", ""),
            crag_answer=r.get("crag_answer", ""),
            linear_summary=LinearBaselineResult.model_validate(r.get("linear_summary") or {}),
            pass_history=[PassSnapshot.model_validate(p) for p in (r.get("pass_history") or [])],
            grade_summary=gs,
            hallucination_report=HallucinationReport.model_validate(r.get("hallucination_report") or {}),
            node_sequence=list(node_seq),
            escalate_to_human=bool(r.get("escalate_to_human", False)),
            latency_ms=int(r.get("latency_ms", 0)),
            created_at=r["created_at"],
        )

    async def list_traces(self, workspace_id: str, limit: int = 30) -> list[TraceRecord]:
        await self.ensure_seeded(workspace_id)
        resp = await self._client.get(
            f"{self._base}/looprag_traces",
            params={"select": "*", "order": "created_at.desc", "limit": str(max(1, min(100, limit)))},
            headers=self._headers(workspace_id),
        )
        resp.raise_for_status()
        return [self._row_to_trace(r) for r in resp.json()]

    async def get_trace(self, workspace_id: str, trace_id: str) -> TraceRecord | None:
        await self.ensure_seeded(workspace_id)
        resp = await self._client.get(
            f"{self._base}/looprag_traces",
            params={"select": "*", "trace_id": f"eq.{trace_id}", "limit": "1"},
            headers=self._headers(workspace_id),
        )
        resp.raise_for_status()
        rows = resp.json()
        return self._row_to_trace(rows[0]) if rows else None

    async def delete_trace(self, workspace_id: str, trace_id: str) -> bool:
        await self.ensure_seeded(workspace_id)
        resp = await self._client.delete(
            f"{self._base}/looprag_traces",
            params={"trace_id": f"eq.{trace_id}", "workspace_id": f"eq.{workspace_id}"},
            headers={**self._headers(workspace_id), "Prefer": "return=representation"},
        )
        resp.raise_for_status()
        return len(resp.json()) > 0

    async def _exact_count(self, table: str, workspace_id: str) -> int:
        headers = {**self._headers(workspace_id), "Prefer": "count=exact"}
        resp = await self._client.head(
            f"{self._base}/{table}",
            params={"select": "workspace_id"},
            headers=headers,
        )
        resp.raise_for_status()
        content_range = resp.headers.get("content-range", "")
        if "/" in content_range:
            total = content_range.rsplit("/", 1)[-1].strip()
            if total.isdigit():
                return int(total)
        return 0

    async def counts(self, workspace_id: str) -> tuple[int, int, int]:
        """Read-only workspace counts; never auto-seeds arbitrary workspaces."""
        d = await self._exact_count("looprag_documents", workspace_id)
        c = await self._exact_count("looprag_chunks", workspace_id)
        t = await self._exact_count("looprag_traces", workspace_id)
        return d, c, t

    async def consume_rate_limit(
        self,
        bucket_key: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int, int]:
        resp = await self._client.post(
            f"{self._base}/rpc/looprag_consume_rate_limit",
            headers=self._headers(rl_bucket=bucket_key),
            json={
                "p_bucket_key": bucket_key,
                "p_limit": limit,
                "p_window_seconds": window_seconds,
            },
        )
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            return False, 0, window_seconds
        row = rows[0]
        return bool(row["allowed"]), int(row["remaining"]), int(row["retry_after_seconds"])

    async def aclose(self) -> None:
        await self._client.aclose()


def build_storage(settings: Settings) -> StorageBackend:
    if settings.use_supabase:
        return SupabaseStorage(settings.supabase_url, settings.supabase_anon_key)
    return SQLiteStorage(settings.sqlite_path)
