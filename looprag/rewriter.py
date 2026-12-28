"""Escalating deterministic query rewriter with optional Pydantic-validated LLM hook."""

from __future__ import annotations

import re

from looprag.config import MAX_TOP_K, Settings
from looprag.embeddings import tokenize
from looprag.grader import _call_optional_json_llm, extract_key_entities
from looprag.models import LLMRewriteOutput, RewriteRecord

# Domain glossary maps informal phrasing and abbreviations to indexed SaaS/legal terminology.
DOMAIN_GLOSSARY: dict[str, str] = {
    "eu": "European Union GDPR EEA",
    "eea": "European Union GDPR",
    "gdpr": "European Union Data Processing Addendum erasure",
    "bail": "termination withdrawal cancellation notice",
    "quit": "termination withdrawal cancellation",
    "cancel": "termination withdrawal refund notice",
    "cancellation": "termination withdrawal refund notice",
    "leave": "termination withdrawal non-renewal",
    "drop": "downgrade decline reclamation SLA",
    "drops": "downgrade decline failure SLA",
    "dropping": "rejection failure retry webhook",
    "clients": "customers enterprise accounts",
    "client": "customer enterprise account",
    "german": "Germany DACH renewal",
    "germany": "DACH renewal invoicing",
    "fix": "recovery runbook replay backoff",
    "recover": "recovery runbook replay backoff",
    "broken": "failure rejection runbook",
    "waiver": "partial fee waiver 15% withdrawal",
    "refund": "fee waiver pro-rated billing error",
    "outage": "uptime SLA service credit P1",
    "sso": "SAML 2.0 SCIM X.509 certificate",
    "slow": "rate limit 429 retry-after latency",
    "backup": "PITR WAL RPO RTO snapshot",
    "keys": "BYOK KMS AES-256-GCM rotation",
}

FILLER_WORDS = frozenset(
    {
        "can",
        "could",
        "please",
        "tell",
        "me",
        "about",
        "we",
        "our",
        "they",
        "their",
        "do",
        "does",
        "did",
        "keep",
        "still",
        "really",
        "just",
        "kind",
        "when",
        "how",
        "what",
        "which",
        "is",
        "are",
        "was",
        "were",
        "the",
        "a",
        "an",
        "and",
        "or",
        "if",
        "after",
        "with",
        "from",
        "into",
        "for",
        "to",
        "of",
        "in",
        "on",
    }
)


async def rewrite_query(
    original_query: str,
    current_query: str,
    attempt: int,
    current_top_k: int,
    settings: Settings,
    *,
    use_external_llm: bool = False,
) -> RewriteRecord:
    """Apply escalating query rewriting strategy and switch retrieval to Hybrid RRF."""
    next_mode = "hybrid_rrf"
    added_terms: list[str] = []

    if attempt == 1:
        strategy = "synonym_expansion"
        next_top_k = min(MAX_TOP_K, current_top_k + 2)
        raw_tokens = tokenize(original_query)
        existing_low = set(raw_tokens)
        expansions: list[str] = []
        for tok in raw_tokens:
            mapped = DOMAIN_GLOSSARY.get(tok)
            if mapped:
                for word in mapped.split():
                    if word.lower() not in existing_low and word.lower() not in {e.lower() for e in expansions}:
                        expansions.append(word)
        added_terms = expansions[:10]
        if added_terms:
            after_query = f"{original_query} {' '.join(added_terms)}".strip()
            rationale = (
                "Pass 1 dense search missed relevant evidence; expanded domain acronyms/slang and "
                "switched to Hybrid RRF (dense + lexical)."
            )
        else:
            core = [t for t in raw_tokens if t not in FILLER_WORDS]
            after_query = " ".join(core) if core else original_query
            added_terms = []
            rationale = (
                "No glossary synonyms found; distilled core query terms and enabled Hybrid RRF."
            )
    else:
        strategy = "entity_decomposition"
        next_top_k = min(MAX_TOP_K, max(current_top_k * 2, 8))
        entities = extract_key_entities(original_query)
        core_tokens = [
            tok
            for tok in tokenize(current_query)
            if tok not in FILLER_WORDS and len(tok) > 2
        ]
        # Keep unique order, placing extracted exact codes/numbers first.
        seen: set[str] = set()
        parts: list[str] = []
        for item in [*entities, *core_tokens]:
            key = item.lower()
            if key not in seen:
                seen.add(key)
                parts.append(item)
        after_query = " ".join(parts[:14]) if parts else original_query
        added_terms = entities[:6]
        rationale = (
            f"Retry {attempt} stripped conversational filler, isolated core constraints, and widened "
            f"candidate pool to top_k={next_top_k}."
        )

    provider = "deterministic"
    if use_external_llm and (settings.gemini_api_key or settings.openai_api_key):
        llm_out = await _optional_llm_rewrite(original_query, strategy, settings)
        if llm_out is not None:
            after_query = llm_out.rewritten_query.strip()
            rationale = f"{llm_out.rationale.strip()} [LLM rewrite]"
            provider = settings.llm_provider

    # Enforce safe length and clean whitespace.
    after_query = re.sub(r"\s+", " ", after_query).strip()[:450]
    return RewriteRecord(
        attempt=attempt,
        strategy=strategy,
        before_query=current_query,
        after_query=after_query,
        added_terms=added_terms,
        next_mode=next_mode,
        next_top_k=next_top_k,
        rationale=rationale,
        provider=provider,
    )


async def _optional_llm_rewrite(
    original_query: str,
    strategy: str,
    settings: Settings,
) -> LLMRewriteOutput | None:
    prompt = (
        f"Rewrite this search query using strategy '{strategy}' for a SaaS policy and incident runbook corpus. "
        'Respond strictly as JSON: {"rewritten_query":"...","rationale":"..."}.\n'
        f"Query: {original_query}"
    )
    raw_json = await _call_optional_json_llm(prompt, settings)
    if not raw_json:
        return None
    try:
        return LLMRewriteOutput.model_validate_json(raw_json)
    except Exception:
        return None
