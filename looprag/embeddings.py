"""Deterministic 384-dimensional normalized embeddings for zero-key reproducibility."""

from __future__ import annotations

import hashlib
import math
import re

from looprag.config import EMBEDDING_DIM

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{1,}")

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "get",
        "has",
        "have",
        "how",
        "if",
        "in",
        "is",
        "it",
        "its",
        "may",
        "my",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "us",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    tokens = [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]
    if keep_stopwords:
        return tokens
    return [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]


def _hash_feature(feature: str) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "little", signed=False)
    idx = raw % EMBEDDING_DIM
    sign = 1.0 if ((raw >> 32) & 1) == 0 else -1.0
    return idx, sign


def embed_text(text: str) -> list[float]:
    """Produce a deterministic L2-normalized 384-dim dense vector."""
    vec = [0.0] * EMBEDDING_DIM
    tokens = tokenize(text)
    if not tokens:
        return vec

    for tok in tokens:
        # Sublinear term contribution keeps long chunks balanced.
        weight = 1.0
        idx, sign = _hash_feature(f"tok:{tok}")
        vec[idx] += sign * weight

        # Character 4-grams capture light morphology (refund/refunds, cancel/cancelled).
        if len(tok) >= 4 and not tok.startswith("err-"):
            padded = f"<{tok}>"
            for i in range(len(padded) - 3):
                gram = padded[i : i + 4]
                g_idx, g_sign = _hash_feature(f"ng4:{gram}")
                vec[g_idx] += g_sign * 0.22

    # Bigrams provide modest phrase context in dense space.
    for i in range(len(tokens) - 1):
        bg_idx, bg_sign = _hash_feature(f"bg:{tokens[i]}_{tokens[i + 1]}")
        vec[bg_idx] += bg_sign * 0.30

    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0] * EMBEDDING_DIM
    return [round(v / norm, 6) for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    # Vectors are normalized; clamp tiny floating drift.
    return max(-1.0, min(1.0, dot))


def format_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def estimate_tokens(text: str) -> int:
    return max(1, len(tokenize(text, keep_stopwords=True)))
