"""Dense Pass 1, Hybrid RRF Pass 2+, and Linear Naive RAG baseline helpers."""

from __future__ import annotations

import math
import re
from collections import Counter

from looprag.config import DEFAULT_RRF_K
from looprag.embeddings import cosine_similarity, embed_text, tokenize
from looprag.grader import grade_chunk, split_sentences
from looprag.models import ChunkRecord, GradedChunk, LinearBaselineResult

_CODE_RE = re.compile(r"\b[A-Z]{2,6}-\d{2,5}\b", re.IGNORECASE)


def compute_okapi_bm25_scores(query: str, chunks: list[ChunkRecord]) -> dict[str, float]:
    """Compute Okapi BM25 lexical scores with exact doc-code/error-code boost (SQLite parity for tsvector)."""
    if not chunks:
        return {}
    q_tokens = tokenize(query)
    q_codes = [m.group(0).lower() for m in _CODE_RE.finditer(query)]
    if not q_tokens and not q_codes:
        return {c.id: 0.0 for c in chunks}

    docs_tokens: list[list[str]] = []
    doc_freq: Counter[str] = Counter()
    for ch in chunks:
        toks = tokenize(f"{ch.doc_code} {ch.doc_title} {ch.category} {ch.content}")
        docs_tokens.append(toks)
        for t in set(toks):
            doc_freq[t] += 1

    n_docs = len(chunks)
    avgdl = sum(len(t) for t in docs_tokens) / max(1, n_docs)
    k1 = 1.5
    b = 0.75

    scores: dict[str, float] = {}
    for ch, toks in zip(chunks, docs_tokens, strict=False):
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for qt in set(q_tokens):
            f = tf.get(qt, 0)
            if f == 0:
                continue
            df = doc_freq.get(qt, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = f + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * ((f * (k1 + 1.0)) / max(1e-9, denom))

        # Mirror Postgres tsvector exact doc_code / error-code weight.
        low_full = f"{ch.doc_code} {ch.doc_title} {ch.content}".lower()
        for code in q_codes:
            if code in ch.doc_code.lower():
                score += 3.5
            elif code in low_full:
                score += 2.2

        scores[ch.id] = score
    return scores


def rank_dense_in_memory(query: str, chunks: list[ChunkRecord], top_k: int) -> list[ChunkRecord]:
    if not chunks:
        return []
    q_vec = embed_text(query)
    scored: list[ChunkRecord] = []
    for ch in chunks:
        c_vec = embed_text(f"{ch.doc_title} {ch.content}")
        sim = cosine_similarity(q_vec, c_vec)
        scored.append(
            ch.model_copy(
                update={
                    "vector_score": sim,
                    "lexical_score": 0.0,
                    "rrf_score": sim,
                }
            )
        )
    scored.sort(key=lambda c: c.vector_score, reverse=True)
    return scored[:top_k]


def rank_hybrid_rrf_in_memory(
    query: str,
    chunks: list[ChunkRecord],
    top_k: int,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[ChunkRecord]:
    if not chunks:
        return []
    q_vec = embed_text(query)
    vec_scores: dict[str, float] = {}
    for ch in chunks:
        c_vec = embed_text(f"{ch.doc_title} {ch.content}")
        vec_scores[ch.id] = cosine_similarity(q_vec, c_vec)

    lex_scores = compute_okapi_bm25_scores(query, chunks)

    vec_ranked = sorted(chunks, key=lambda c: vec_scores[c.id], reverse=True)
    vec_rank_map = {c.id: idx + 1 for idx, c in enumerate(vec_ranked)}

    lex_candidates = [c for c in chunks if lex_scores.get(c.id, 0.0) > 0.0]
    lex_candidates.sort(key=lambda c: lex_scores[c.id], reverse=True)
    lex_rank_map = {c.id: idx + 1 for idx, c in enumerate(lex_candidates)}

    fused: list[ChunkRecord] = []
    for ch in chunks:
        v_r = vec_rank_map.get(ch.id)
        l_r = lex_rank_map.get(ch.id)
        rrf = (1.0 / (rrf_k + v_r) if v_r else 0.0) + (1.0 / (rrf_k + l_r) if l_r else 0.0)
        fused.append(
            ch.model_copy(
                update={
                    "vector_score": vec_scores[ch.id],
                    "lexical_score": lex_scores.get(ch.id, 0.0),
                    "rrf_score": rrf,
                }
            )
        )
    fused.sort(key=lambda c: (c.rrf_score, c.lexical_score, c.vector_score), reverse=True)
    return fused[:top_k]


def synthesize_extractive_answer(
    query: str,
    chunks: list[GradedChunk],
    *,
    simulate_hallucination: bool = False,
) -> str:
    """Build a concise cited answer strictly from top retrieved chunks (zero fabricated prose)."""
    if not chunks:
        return "No documents were retrieved for this query."

    q_tokens = set(tokenize(query))
    picked_sentences: list[tuple[float, str, str]] = []
    seen_norm: set[str] = set()

    for ch in chunks[:3]:
        for sent in split_sentences(ch.content):
            norm = sent.lower().strip()
            if norm in seen_norm or len(sent) < 20:
                continue
            s_tokens = set(tokenize(sent))
            overlap = (len(q_tokens & s_tokens) / len(q_tokens)) if q_tokens else 0.0
            score = overlap + (ch.relevance_score * 0.5)
            seen_norm.add(norm)
            picked_sentences.append((score, sent.rstrip(".") + ".", ch.doc_code))

    picked_sentences.sort(key=lambda item: item[0], reverse=True)
    top_lines = [f"{sent.rstrip('.')} [{code}]." for _, sent, code in picked_sentences[:2]]
    if not top_lines:
        first = chunks[0]
        top_lines = [f"{first.content[:220].strip().rstrip('.')} [{first.doc_code}]."]

    answer = " ".join(top_lines)
    if simulate_hallucination:
        # Explicit diagnostic drift injected only when user selects the Unsupported Claim Catch preset.
        if "15%" in answer:
            answer = (
                f"{answer} Additionally, approved accounts automatically receive a 25% bonus credit "
                f"and instant 24-hour wire settlement."
            )
        else:
            answer = (
                f"{answer} Additionally, this policy guarantees a 42% rebate within 2 business days."
            )
    return answer


def build_linear_baseline(
    query: str,
    pass1_chunks: list[ChunkRecord],
    threshold: float,
    top_k: int,
    *,
    simulate_hallucination: bool = False,
) -> LinearBaselineResult:
    """Simulate a blind straight-line Naive RAG answer from Pass 1 dense chunks."""
    graded = [grade_chunk(query, ch, threshold) for ch in pass1_chunks]
    relevant_count = sum(1 for c in graded if c.grade == "RELEVANT")
    avg_rel = round(sum(c.relevance_score for c in graded) / len(graded), 3) if graded else 0.0
    answer = synthesize_extractive_answer(
        query,
        graded,
        simulate_hallucination=simulate_hallucination,
    )
    has_injection = any(c.untrusted_injection for c in graded)

    if not graded:
        risk = "Empty corpus returned no context."
        ungrounded = True
    elif has_injection:
        risk = "Blindly ingested an untrusted prompt-injection chunk."
        ungrounded = True
    elif relevant_count == 0:
        risk = "0 relevant chunks fed directly to generation (high hallucination risk)."
        ungrounded = True
    elif simulate_hallucination:
        risk = "No post-generation verifier; unverified numeric claim leaked to user."
        ungrounded = True
    elif relevant_count == 1:
        risk = "Weak single-chunk coverage without query rewrite retry."
        ungrounded = True
    else:
        risk = "Adequate single-pass context, though unverified by hallucination gate."
        ungrounded = False

    return LinearBaselineResult(
        query=query,
        top_k=top_k,
        chunks=graded,
        relevant_count=relevant_count,
        avg_relevance=avg_rel,
        answer=answer,
        risk_flag=risk,
        ungrounded_claim_warning=ungrounded,
    )
