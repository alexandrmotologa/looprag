"""FastAPI REST and Server-Sent Events (SSE) API for looprag."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from looprag.config import (
    DOC_CODE_PATTERN,
    EMBEDDING_MODEL_ID,
    RATE_LIMIT_INGEST_PER_MIN,
    RATE_LIMIT_RUNS_PER_MIN,
    RATE_LIMIT_WINDOW_SECONDS,
    Settings,
    load_settings,
    validate_workspace_id,
)
from looprag.graph import run_crag_pipeline
from looprag.models import (
    DocumentCreateRequest,
    DocumentCreateResponse,
    DocumentSummary,
    HealthResponse,
    PresetQuery,
    RunRequest,
    TraceRecord,
)
from looprag.seed import SEED_PRESETS
from looprag.storage import (
    DuplicateDocCodeError,
    StorageBackend,
    WorkspaceLimitError,
    build_storage,
)

load_dotenv()
logger = logging.getLogger(__name__)


def _client_bucket(request: Request, settings: Settings, scope: str) -> str:
    raw_ip = request.client.host if request.client else "unknown"
    if settings.trust_proxy_headers:
        vercel_ip = request.headers.get("x-vercel-forwarded-for", "").strip()
        real_ip = request.headers.get("x-real-ip", "").strip()
        forwarded = request.headers.get("x-forwarded-for", "").strip()
        if vercel_ip:
            raw_ip = vercel_ip.split(",")[-1].strip()
        elif real_ip:
            raw_ip = real_ip
        elif forwarded:
            # Use rightmost hop appended by the trusted proxy rather than client-spoofable index 0.
            raw_ip = forwarded.split(",")[-1].strip()
    digest = hashlib.sha256(f"{settings.ip_salt}:{raw_ip}".encode()).hexdigest()[:24]
    return f"lr:{scope}:{digest}"


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=True)}\n\n"


def create_app(
    settings_override: Settings | None = None,
    storage_override: StorageBackend | None = None,
) -> FastAPI:
    settings = settings_override or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if storage_override is not None:
            app.state.storage = storage_override
            app.state.owns_storage = False
        else:
            app.state.storage = build_storage(settings)
            app.state.owns_storage = True
        try:
            yield
        finally:
            if app.state.owns_storage:
                await app.state.storage.aclose()

    app = FastAPI(
        title="looprag API",
        version="0.1.0",
        description="Cyclic Corrective RAG (CRAG) and Self-RAG LangGraph engine with SSE streaming.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.storage = storage_override

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "x-looprag-workspace-id"],
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    def _get_storage(request: Request) -> StorageBackend:
        storage: StorageBackend | None = getattr(request.app.state, "storage", None)
        if storage is None:
            storage = build_storage(settings)
            request.app.state.storage = storage
            request.app.state.owns_storage = True
        return storage

    async def _enforce_rate_limit(request: Request, scope: str, limit: int) -> None:
        storage = _get_storage(request)
        bucket = _client_bucket(request, settings, scope)
        allowed, _remaining, retry_after = await storage.consume_rate_limit(
            bucket, limit, RATE_LIMIT_WINDOW_SECONDS
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded. Retry after {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )

    @app.get("/api/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        storage = _get_storage(request)
        ws = validate_workspace_id(request.headers.get("x-looprag-workspace-id"))
        doc_count, chunk_count, trace_count = await storage.counts(ws)
        return HealthResponse(
            status="ok",
            storage_backend=storage.backend_name,
            lexical_engine=storage.lexical_engine,
            llm_provider=settings.llm_provider,
            embedding_model=EMBEDDING_MODEL_ID,
            document_count=doc_count,
            chunk_count=chunk_count,
            trace_count=trace_count,
        )

    @app.get("/api/presets", response_model=list[PresetQuery])
    async def presets() -> list[PresetQuery]:
        return SEED_PRESETS

    @app.post("/api/run", response_model=TraceRecord)
    async def run_sync(request: Request, payload: RunRequest) -> TraceRecord:
        await _enforce_rate_limit(request, "run", RATE_LIMIT_RUNS_PER_MIN)
        storage = _get_storage(request)
        ws = validate_workspace_id(request.headers.get("x-looprag-workspace-id"))

        async def _retriever(query: str, mode, top_k: int):
            return await storage.retrieve_chunks(ws, query, mode, top_k)

        trace = await run_crag_pipeline(
            workspace_id=ws,
            request=payload,
            retriever=_retriever,
            settings=settings,
        )
        await storage.save_trace(trace)
        return trace

    @app.post("/api/run/stream")
    async def run_stream(request: Request, payload: RunRequest) -> StreamingResponse:
        await _enforce_rate_limit(request, "stream", RATE_LIMIT_RUNS_PER_MIN)
        storage = _get_storage(request)
        ws = validate_workspace_id(request.headers.get("x-looprag-workspace-id"))

        async def event_generator() -> AsyncIterator[str]:
            queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

            async def emit(ev: dict[str, Any]) -> None:
                await queue.put(ev)

            async def _retriever(query: str, mode, top_k: int):
                return await storage.retrieve_chunks(ws, query, mode, top_k)

            async def _worker() -> None:
                try:
                    trace = await run_crag_pipeline(
                        workspace_id=ws,
                        request=payload,
                        retriever=_retriever,
                        settings=settings,
                        emit=emit,
                    )
                    await storage.save_trace(trace)
                    await queue.put({"event": "done", "trace": trace.model_dump()})
                except asyncio.CancelledError:
                    raise
                except Exception:  # pragma: no cover - defensive SSE error envelope
                    logger.exception("Unhandled error inside CRAG stream worker")
                    await queue.put(
                        {
                            "event": "error",
                            "message": "Pipeline execution failed due to an internal error.",
                        }
                    )
                finally:
                    await queue.put(None)

            task = asyncio.create_task(_worker())
            try:
                while True:
                    if await request.is_disconnected():
                        task.cancel()
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=1.0)
                    except TimeoutError:
                        continue
                    if item is None:
                        break
                    ev_name = str(item.pop("event", "message"))
                    yield _format_sse(ev_name, item)
            except asyncio.CancelledError:
                task.cancel()
                raise
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/traces", response_model=list[TraceRecord])
    async def list_traces(
        request: Request,
        limit: int = Query(default=30, ge=1, le=100),
    ) -> list[TraceRecord]:
        storage = _get_storage(request)
        ws = validate_workspace_id(request.headers.get("x-looprag-workspace-id"))
        return await storage.list_traces(ws, limit=limit)

    @app.get("/api/traces/{trace_id}", response_model=TraceRecord)
    async def get_trace(request: Request, trace_id: str) -> TraceRecord:
        storage = _get_storage(request)
        ws = validate_workspace_id(request.headers.get("x-looprag-workspace-id"))
        found = await storage.get_trace(ws, trace_id)
        if found is None:
            raise HTTPException(status_code=404, detail="Trace not found.")
        return found

    @app.delete("/api/traces/{trace_id}")
    async def delete_trace(request: Request, trace_id: str) -> JSONResponse:
        storage = _get_storage(request)
        ws = validate_workspace_id(request.headers.get("x-looprag-workspace-id"))
        deleted = await storage.delete_trace(ws, trace_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Trace not found.")
        return JSONResponse({"deleted": True, "trace_id": trace_id})

    @app.get("/api/corpus", response_model=list[DocumentSummary])
    async def list_corpus(request: Request) -> list[DocumentSummary]:
        storage = _get_storage(request)
        ws = validate_workspace_id(request.headers.get("x-looprag-workspace-id"))
        return await storage.list_documents(ws)

    @app.post("/api/corpus", response_model=DocumentCreateResponse, status_code=201)
    async def create_corpus_doc(
        request: Request,
        payload: DocumentCreateRequest,
    ) -> DocumentCreateResponse:
        await _enforce_rate_limit(request, "ingest", RATE_LIMIT_INGEST_PER_MIN)
        normalized_code = payload.doc_code.strip().upper().replace(" ", "-")
        if not DOC_CODE_PATTERN.match(normalized_code):
            raise HTTPException(
                status_code=422,
                detail="Document code must match 2-32 uppercase alphanumeric, hyphen, or underscore characters.",
            )
        storage = _get_storage(request)
        ws = validate_workspace_id(request.headers.get("x-looprag-workspace-id"))
        try:
            doc, chunks_created, signals = await storage.create_document(ws, payload)
        except DuplicateDocCodeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except WorkspaceLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return DocumentCreateResponse(
            document=doc,
            chunks_created=chunks_created,
            injection_signals=signals,
        )

    @app.delete("/api/corpus/{doc_id}")
    async def delete_corpus_doc(request: Request, doc_id: str) -> JSONResponse:
        storage = _get_storage(request)
        ws = validate_workspace_id(request.headers.get("x-looprag-workspace-id"))
        deleted = await storage.delete_document(ws, doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        return JSONResponse({"deleted": True, "doc_id": doc_id})

    return app


app = create_app()
