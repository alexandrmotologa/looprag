-- looprag isolated schema for PostgreSQL / Supabase
-- Features:
--   1. pgvector(384) HNSW cosine similarity index
--   2. tsvector GIN full-text search index (simple + english weights)
--   3. Dense search (Pass 1) and Hybrid RRF search (Pass 2+) RPCs
--   4. Atomic fixed-window rate limiting RPC
--   5. Fail-closed workspace-scoped Row-Level Security (RLS)
--   6. Zero SECURITY DEFINER functions (strict SECURITY INVOKER)

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;

-- Extract and validate workspace ID from PostgREST request headers (fail-closed)
CREATE OR REPLACE FUNCTION public.looprag_current_workspace()
RETURNS text
LANGUAGE plpgsql
STABLE
SECURITY INVOKER
SET search_path = public, extensions
AS $$
DECLARE
  headers_raw text;
  ws_id text;
BEGIN
  headers_raw := current_setting('request.headers', true);
  IF headers_raw IS NULL OR btrim(headers_raw) = '' THEN
    RETURN NULL;
  END IF;
  ws_id := lower(btrim(coalesce(headers_raw::jsonb ->> 'x-looprag-workspace-id', '')));
  IF ws_id ~ '^[a-z0-9][a-z0-9_-]{3,63}$' THEN
    RETURN ws_id;
  END IF;
  RETURN NULL;
EXCEPTION WHEN others THEN
  RETURN NULL;
END;
$$;

-- Extract scoped rate-limit bucket key from PostgREST request headers (fail-closed)
CREATE OR REPLACE FUNCTION public.looprag_current_rl_bucket()
RETURNS text
LANGUAGE plpgsql
STABLE
SECURITY INVOKER
SET search_path = public, extensions
AS $$
DECLARE
  headers_raw text;
  bucket text;
BEGIN
  headers_raw := current_setting('request.headers', true);
  IF headers_raw IS NULL OR btrim(headers_raw) = '' THEN
    RETURN NULL;
  END IF;
  bucket := btrim(coalesce(headers_raw::jsonb ->> 'x-looprag-rl-bucket', ''));
  IF bucket ~ '^[a-z0-9][a-z0-9:_-]{3,120}$' THEN
    RETURN bucket;
  END IF;
  RETURN NULL;
EXCEPTION WHEN others THEN
  RETURN NULL;
END;
$$;

-- 1. Visitor / team workspace registry
CREATE TABLE IF NOT EXISTS public.looprag_workspaces (
  id text PRIMARY KEY CHECK (id ~ '^[a-z0-9][a-z0-9_-]{3,63}$'),
  created_at timestamptz NOT NULL DEFAULT now(),
  last_seen_at timestamptz NOT NULL DEFAULT now()
);

-- 2. Indexed knowledge base documents
CREATE TABLE IF NOT EXISTS public.looprag_documents (
  id text PRIMARY KEY,
  workspace_id text NOT NULL CHECK (workspace_id ~ '^[a-z0-9][a-z0-9_-]{3,63}$'),
  doc_code text NOT NULL,
  title text NOT NULL,
  category text NOT NULL,
  content text NOT NULL,
  is_seeded boolean NOT NULL DEFAULT false,
  is_custom boolean NOT NULL DEFAULT false,
  has_injection_warning boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (workspace_id, doc_code)
);

CREATE INDEX IF NOT EXISTS idx_looprag_documents_ws_created
  ON public.looprag_documents (workspace_id, created_at DESC);

-- 3. Retrievable chunks with pgvector(384) HNSW and tsvector GIN
CREATE TABLE IF NOT EXISTS public.looprag_chunks (
  id text PRIMARY KEY,
  workspace_id text NOT NULL CHECK (workspace_id ~ '^[a-z0-9][a-z0-9_-]{3,63}$'),
  doc_id text NOT NULL REFERENCES public.looprag_documents(id) ON DELETE CASCADE,
  doc_code text NOT NULL,
  doc_title text NOT NULL,
  category text NOT NULL,
  chunk_index integer NOT NULL CHECK (chunk_index >= 0),
  content text NOT NULL,
  token_count integer NOT NULL DEFAULT 0 CHECK (token_count >= 0),
  embedding extensions.vector(384) NOT NULL,
  tsv tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('simple', coalesce(doc_code, '')), 'A') ||
    setweight(to_tsvector('english', coalesce(doc_title, '') || ' ' || coalesce(category, '')), 'B') ||
    setweight(to_tsvector('english', coalesce(content, '')), 'C')
  ) STORED,
  is_seeded boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (workspace_id, doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_looprag_chunks_hnsw
  ON public.looprag_chunks
  USING hnsw (embedding extensions.vector_cosine_ops)
  WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_looprag_chunks_tsv
  ON public.looprag_chunks
  USING gin (tsv);

CREATE INDEX IF NOT EXISTS idx_looprag_chunks_ws_doc
  ON public.looprag_chunks (workspace_id, doc_id);

-- 4. Saved CRAG execution traces for /traces inspector and CSV/JSON export
CREATE TABLE IF NOT EXISTS public.looprag_traces (
  trace_id text PRIMARY KEY,
  workspace_id text NOT NULL CHECK (workspace_id ~ '^[a-z0-9][a-z0-9_-]{3,63}$'),
  original_query text NOT NULL,
  preset_key text,
  final_status text NOT NULL CHECK (final_status IN ('verified', 'revised', 'abstain')),
  engine_mode text NOT NULL DEFAULT 'deterministic',
  retry_count integer NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
  revision_count integer NOT NULL DEFAULT 0 CHECK (revision_count >= 0),
  relevance_threshold double precision NOT NULL DEFAULT 0.48,
  max_retries integer NOT NULL DEFAULT 2,
  hallucination_check_enabled boolean NOT NULL DEFAULT true,
  linear_answer text NOT NULL DEFAULT '',
  crag_answer text NOT NULL DEFAULT '',
  linear_summary jsonb NOT NULL DEFAULT '{}'::jsonb,
  pass_history jsonb NOT NULL DEFAULT '[]'::jsonb,
  grade_summary jsonb NOT NULL DEFAULT '{}'::jsonb,
  hallucination_report jsonb NOT NULL DEFAULT '{}'::jsonb,
  escalate_to_human boolean NOT NULL DEFAULT false,
  latency_ms integer NOT NULL DEFAULT 0 CHECK (latency_ms >= 0),
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_looprag_traces_ws_created
  ON public.looprag_traces (workspace_id, created_at DESC);

-- 5. Fixed-window atomic rate limiter table
CREATE TABLE IF NOT EXISTS public.looprag_rate_limits (
  bucket_key text PRIMARY KEY CHECK (bucket_key ~ '^[a-z0-9][a-z0-9:_-]{3,120}$'),
  window_start timestamptz NOT NULL DEFAULT now(),
  request_count integer NOT NULL DEFAULT 1 CHECK (request_count >= 0)
);

-- Enable Row-Level Security on all looprag_* tables
ALTER TABLE public.looprag_workspaces ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.looprag_documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.looprag_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.looprag_traces ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.looprag_rate_limits ENABLE ROW LEVEL SECURITY;

-- Fail-closed RLS policies scoped to x-looprag-workspace-id header
CREATE POLICY looprag_workspaces_select ON public.looprag_workspaces
  FOR SELECT TO anon, authenticated
  USING (id = public.looprag_current_workspace());

CREATE POLICY looprag_workspaces_insert ON public.looprag_workspaces
  FOR INSERT TO anon, authenticated
  WITH CHECK (id = public.looprag_current_workspace());

CREATE POLICY looprag_workspaces_update ON public.looprag_workspaces
  FOR UPDATE TO anon, authenticated
  USING (id = public.looprag_current_workspace())
  WITH CHECK (id = public.looprag_current_workspace());

CREATE POLICY looprag_documents_select ON public.looprag_documents
  FOR SELECT TO anon, authenticated
  USING (workspace_id = public.looprag_current_workspace());

CREATE POLICY looprag_documents_insert ON public.looprag_documents
  FOR INSERT TO anon, authenticated
  WITH CHECK (workspace_id = public.looprag_current_workspace());

CREATE POLICY looprag_documents_update ON public.looprag_documents
  FOR UPDATE TO anon, authenticated
  USING (workspace_id = public.looprag_current_workspace())
  WITH CHECK (workspace_id = public.looprag_current_workspace());

CREATE POLICY looprag_documents_delete ON public.looprag_documents
  FOR DELETE TO anon, authenticated
  USING (workspace_id = public.looprag_current_workspace());

CREATE POLICY looprag_chunks_select ON public.looprag_chunks
  FOR SELECT TO anon, authenticated
  USING (workspace_id = public.looprag_current_workspace());

CREATE POLICY looprag_chunks_insert ON public.looprag_chunks
  FOR INSERT TO anon, authenticated
  WITH CHECK (workspace_id = public.looprag_current_workspace());

CREATE POLICY looprag_chunks_delete ON public.looprag_chunks
  FOR DELETE TO anon, authenticated
  USING (workspace_id = public.looprag_current_workspace());

CREATE POLICY looprag_traces_select ON public.looprag_traces
  FOR SELECT TO anon, authenticated
  USING (workspace_id = public.looprag_current_workspace());

CREATE POLICY looprag_traces_insert ON public.looprag_traces
  FOR INSERT TO anon, authenticated
  WITH CHECK (workspace_id = public.looprag_current_workspace());

CREATE POLICY looprag_traces_delete ON public.looprag_traces
  FOR DELETE TO anon, authenticated
  USING (workspace_id = public.looprag_current_workspace());

CREATE POLICY looprag_rate_limits_select ON public.looprag_rate_limits
  FOR SELECT TO anon, authenticated
  USING (bucket_key = public.looprag_current_rl_bucket());

CREATE POLICY looprag_rate_limits_insert ON public.looprag_rate_limits
  FOR INSERT TO anon, authenticated
  WITH CHECK (bucket_key = public.looprag_current_rl_bucket());

CREATE POLICY looprag_rate_limits_update ON public.looprag_rate_limits
  FOR UPDATE TO anon, authenticated
  USING (bucket_key = public.looprag_current_rl_bucket())
  WITH CHECK (bucket_key = public.looprag_current_rl_bucket());

-- Pass 1: dense-only vector search via pgvector HNSW
CREATE OR REPLACE FUNCTION public.looprag_dense_search(
  p_query_embedding text,
  p_limit integer DEFAULT 5
)
RETURNS TABLE (
  id text,
  doc_id text,
  doc_code text,
  doc_title text,
  category text,
  chunk_index integer,
  content text,
  token_count integer,
  vector_score double precision,
  lexical_score double precision,
  rrf_score double precision
)
LANGUAGE plpgsql
STABLE
SECURITY INVOKER
SET search_path = public, extensions
AS $$
DECLARE
  ws_id text;
  q_vec extensions.vector(384);
  safe_limit integer;
BEGIN
  ws_id := public.looprag_current_workspace();
  IF ws_id IS NULL THEN
    RETURN;
  END IF;
  q_vec := p_query_embedding::extensions.vector(384);
  safe_limit := least(greatest(coalesce(p_limit, 5), 1), 20);

  RETURN QUERY
  SELECT
    c.id,
    c.doc_id,
    c.doc_code,
    c.doc_title,
    c.category,
    c.chunk_index,
    c.content,
    c.token_count,
    round((1.0 - (c.embedding <=> q_vec))::numeric, 6)::double precision AS vector_score,
    0.0::double precision AS lexical_score,
    round((1.0 - (c.embedding <=> q_vec))::numeric, 6)::double precision AS rrf_score
  FROM public.looprag_chunks c
  WHERE c.workspace_id = ws_id
  ORDER BY c.embedding <=> q_vec ASC
  LIMIT safe_limit;
END;
$$;

-- Pass 2+: hybrid pgvector + tsvector Reciprocal Rank Fusion (RRF) search
CREATE OR REPLACE FUNCTION public.looprag_hybrid_search(
  p_query_text text,
  p_query_embedding text,
  p_limit integer DEFAULT 5,
  p_rrf_k integer DEFAULT 60
)
RETURNS TABLE (
  id text,
  doc_id text,
  doc_code text,
  doc_title text,
  category text,
  chunk_index integer,
  content text,
  token_count integer,
  vector_score double precision,
  lexical_score double precision,
  rrf_score double precision
)
LANGUAGE plpgsql
STABLE
SECURITY INVOKER
SET search_path = public, extensions
AS $$
DECLARE
  ws_id text;
  q_vec extensions.vector(384);
  ts_q tsquery;
  clean_query text;
  safe_limit integer;
  safe_k double precision;
BEGIN
  ws_id := public.looprag_current_workspace();
  IF ws_id IS NULL THEN
    RETURN;
  END IF;
  clean_query := btrim(coalesce(p_query_text, ''));
  q_vec := p_query_embedding::extensions.vector(384);
  safe_limit := least(greatest(coalesce(p_limit, 5), 1), 20);
  safe_k := least(greatest(coalesce(p_rrf_k, 60), 1), 200)::double precision;

  IF clean_query <> '' THEN
    SELECT array_to_string(array_agg(DISTINCT lex), ' | ')::tsquery
      INTO ts_q
    FROM unnest(tsvector_to_array(to_tsvector('english', clean_query))) AS lex
    WHERE lex ~ '^[a-z0-9]+$';
  END IF;

  RETURN QUERY
  WITH scoped AS (
    SELECT c.*
    FROM public.looprag_chunks c
    WHERE c.workspace_id = ws_id
  ),
  vec_ranked AS (
    SELECT
      s.id,
      (1.0 - (s.embedding <=> q_vec))::double precision AS v_score,
      row_number() OVER (ORDER BY s.embedding <=> q_vec ASC) AS v_rank
    FROM scoped s
    ORDER BY s.embedding <=> q_vec ASC
    LIMIT 40
  ),
  lex_ranked AS (
    SELECT
      s.id,
      (
        CASE WHEN clean_query <> '' AND position(lower(s.doc_code) IN lower(clean_query)) > 0 THEN 3.0 ELSE 0.0 END +
        CASE WHEN ts_q IS NOT NULL THEN ts_rank_cd(s.tsv, ts_q)::double precision ELSE 0.0 END
      ) AS l_score,
      row_number() OVER (
        ORDER BY (
          CASE WHEN clean_query <> '' AND position(lower(s.doc_code) IN lower(clean_query)) > 0 THEN 3.0 ELSE 0.0 END +
          CASE WHEN ts_q IS NOT NULL THEN ts_rank_cd(s.tsv, ts_q)::double precision ELSE 0.0 END
        ) DESC, s.chunk_index ASC
      ) AS l_rank
    FROM scoped s
    WHERE (
      clean_query <> '' AND (
        position(lower(s.doc_code) IN lower(clean_query)) > 0
        OR (ts_q IS NOT NULL AND s.tsv @@ ts_q)
      )
    )
    LIMIT 40
  ),
  fused AS (
    SELECT
      coalesce(v.id, l.id) AS id,
      coalesce(v.v_score, 0.0) AS vector_score,
      coalesce(l.l_score, 0.0) AS lexical_score,
      (coalesce(1.0 / (safe_k + v.v_rank), 0.0) + coalesce(1.0 / (safe_k + l.l_rank), 0.0)) AS rrf_score
    FROM vec_ranked v
    FULL OUTER JOIN lex_ranked l ON v.id = l.id
  )
  SELECT
    s.id,
    s.doc_id,
    s.doc_code,
    s.doc_title,
    s.category,
    s.chunk_index,
    s.content,
    s.token_count,
    round(f.vector_score::numeric, 6)::double precision AS vector_score,
    round(f.lexical_score::numeric, 6)::double precision AS lexical_score,
    round(f.rrf_score::numeric, 6)::double precision AS rrf_score
  FROM fused f
  JOIN scoped s ON s.id = f.id
  ORDER BY f.rrf_score DESC, f.vector_score DESC
  LIMIT safe_limit;
END;
$$;

-- Atomic fixed-window rate limiter RPC scoped by x-looprag-rl-bucket
CREATE OR REPLACE FUNCTION public.looprag_consume_rate_limit(
  p_bucket_key text,
  p_limit integer DEFAULT 60,
  p_window_seconds integer DEFAULT 60
)
RETURNS TABLE (
  allowed boolean,
  remaining integer,
  retry_after_seconds integer
)
LANGUAGE plpgsql
VOLATILE
SECURITY INVOKER
SET search_path = public, extensions
AS $$
DECLARE
  active_bucket text;
  now_ts timestamptz := now();
  win_interval interval;
  rec public.looprag_rate_limits%ROWTYPE;
BEGIN
  active_bucket := public.looprag_current_rl_bucket();
  IF active_bucket IS NULL OR active_bucket <> btrim(coalesce(p_bucket_key, '')) THEN
    RETURN QUERY SELECT false, 0, greatest(1, coalesce(p_window_seconds, 60));
    RETURN;
  END IF;

  win_interval := make_interval(secs => greatest(1, coalesce(p_window_seconds, 60)));

  INSERT INTO public.looprag_rate_limits AS rl (bucket_key, window_start, request_count)
  VALUES (active_bucket, now_ts, 1)
  ON CONFLICT (bucket_key) DO UPDATE SET
    request_count = CASE
      WHEN rl.window_start + win_interval <= now_ts THEN 1
      ELSE rl.request_count + 1
    END,
    window_start = CASE
      WHEN rl.window_start + win_interval <= now_ts THEN now_ts
      ELSE rl.window_start
    END
  RETURNING * INTO rec;

  IF rec.request_count > p_limit THEN
    RETURN QUERY SELECT
      false,
      0,
      greatest(1, ceil(extract(epoch FROM ((rec.window_start + win_interval) - now_ts)))::integer);
  ELSE
    RETURN QUERY SELECT
      true,
      greatest(0, p_limit - rec.request_count),
      0;
  END IF;
END;
$$;

GRANT USAGE ON SCHEMA public TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE ON public.looprag_workspaces TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.looprag_documents TO anon, authenticated;
GRANT SELECT, INSERT, DELETE ON public.looprag_chunks TO anon, authenticated;
GRANT SELECT, INSERT, DELETE ON public.looprag_traces TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE ON public.looprag_rate_limits TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.looprag_current_workspace() TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.looprag_current_rl_bucket() TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.looprag_dense_search(text, integer) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.looprag_hybrid_search(text, text, integer, integer) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.looprag_consume_rate_limit(text, integer, integer) TO anon, authenticated;
