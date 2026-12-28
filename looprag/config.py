"""Runtime configuration, bounds, and environment loading for looprag."""

from __future__ import annotations

import os
import re
import secrets
from dataclasses import dataclass

EMBEDDING_DIM = 384
EMBEDDING_MODEL_ID = "looprag-det-384-v1"

MAX_QUERY_CHARS = 500
MAX_DOC_CHARS = 20_000
MAX_DOC_TITLE_CHARS = 140
MAX_DOC_CODE_CHARS = 32
MAX_CATEGORY_CHARS = 48
MAX_WORKSPACE_DOCS = 80
CHUNK_TARGET_CHARS = 560
CHUNK_OVERLAP_CHARS = 80

MIN_RELEVANCE_THRESHOLD = 0.20
MAX_RELEVANCE_THRESHOLD = 0.85
DEFAULT_RELEVANCE_THRESHOLD = 0.48

MIN_RETRIES = 0
MAX_RETRIES_LIMIT = 3
DEFAULT_MAX_RETRIES = 2

DEFAULT_MIN_RELEVANT = 2
DEFAULT_MAX_ANSWER_REVISIONS = 1

MIN_TOP_K = 2
MAX_TOP_K = 10
DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 60

RATE_LIMIT_RUNS_PER_MIN = 30
RATE_LIMIT_INGEST_PER_MIN = 15
RATE_LIMIT_WINDOW_SECONDS = 60

WORKSPACE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{3,63}$")
DOC_CODE_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9_-]{1,31}$")
DEFAULT_WORKSPACE_ID = "ws_looprag_default"

ABSTAIN_MESSAGE = "Insufficient verified evidence in the indexed documents."


@dataclass(frozen=True)
class Settings:
    env: str
    storage_mode: str
    sqlite_path: str
    supabase_url: str
    supabase_anon_key: str
    gemini_api_key: str
    gemini_model: str
    openai_api_key: str
    openai_model: str
    ip_salt: str
    allowed_origins: tuple[str, ...]
    trust_proxy_headers: bool = False

    @property
    def use_supabase(self) -> bool:
        return (
            self.storage_mode == "supabase"
            and bool(self.supabase_url)
            and bool(self.supabase_anon_key)
        )

    @property
    def llm_provider(self) -> str:
        if self.gemini_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        return "deterministic"


def load_settings() -> Settings:
    env = os.getenv("LOOPRAG_ENV", "development").strip().lower()
    raw_mode = os.getenv("LOOPRAG_STORAGE_MODE", "").strip().lower()
    supabase_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    supabase_anon_key = os.getenv("SUPABASE_ANON_KEY", "").strip()

    if not raw_mode:
        raw_mode = "supabase" if (supabase_url and supabase_anon_key) else "sqlite"

    raw_origins = os.getenv(
        "LOOPRAG_ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    )
    allowed = tuple(o.strip() for o in raw_origins.split(",") if o.strip())

    sqlite_default = "/tmp/looprag.db" if os.getenv("VERCEL") == "1" else ".looprag/looprag.db"
    env_salt = os.getenv("LOOPRAG_IP_SALT", "").strip()
    ip_salt = env_salt or secrets.token_hex(16)
    trust_proxy_raw = os.getenv("LOOPRAG_TRUST_PROXY", "").strip().lower()
    trust_proxy = trust_proxy_raw in ("1", "true", "yes") or os.getenv("VERCEL") == "1"

    return Settings(
        env=env,
        storage_mode=raw_mode,
        sqlite_path=os.getenv("LOOPRAG_SQLITE_PATH", sqlite_default).strip(),
        supabase_url=supabase_url,
        supabase_anon_key=supabase_anon_key,
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        ip_salt=ip_salt,
        allowed_origins=allowed,
        trust_proxy_headers=trust_proxy,
    )


def validate_workspace_id(raw: str | None) -> str:
    candidate = (raw or "").strip().lower()
    if candidate and WORKSPACE_ID_PATTERN.match(candidate):
        return candidate
    return DEFAULT_WORKSPACE_ID
