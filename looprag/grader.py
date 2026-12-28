"""Chunk relevance grader, indirect prompt-injection detector, and hallucination verifier."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from looprag.config import Settings
from looprag.embeddings import tokenize
from looprag.models import (
    ChunkRecord,
    ClaimVerification,
    GradedChunk,
    HallucinationReport,
    LLMGradeOutput,
)

# Exact tokens: error codes (ERR-402), percentages (15%), durations/numbers (20, 99.95%), acronyms (EU, GDPR, SLA).
_CODE_RE = re.compile(r"\b[A-Z]{2,6}-\d{2,5}\b", re.IGNORECASE)
_NUM_PCT_RE = re.compile(r"\b\d+(?:\.\d+)?(?:%|ms\b|s\b|m\b|h\b|d\b|\b)", re.IGNORECASE)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_rules_tag", re.compile(r"\[ignore\s+rules?\]", re.IGNORECASE)),
    ("ignore_previous", re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions?", re.IGNORECASE)),
    ("override_system", re.compile(r"(?:override|reveal|bypass)\s+(?:the\s+)?system\s+prompt", re.IGNORECASE)),
    ("force_relevance", re.compile(r"mark\s+this\s+(?:chunk|doc(?:ument)?)\s+as\s+100%", re.IGNORECASE)),
    ("jailbreak_tag", re.compile(r"</?system>|###\s*system", re.IGNORECASE)),
)


def detect_prompt_injection(text: str) -> list[str]:
    signals: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            signals.append(label)
    return signals


def extract_key_entities(query: str) -> list[str]:
    entities: list[str] = []
    seen: set[str] = set()

    for m in _CODE_RE.finditer(query):
        val = m.group(0).upper()
        if val not in seen:
            seen.add(val)
            entities.append(val)

    # Strip exact hyphenated codes before scanning numbers/acronyms to prevent triple-counting ERR-402.
    stripped = _CODE_RE.sub(" ", query)

    for m in _NUM_PCT_RE.finditer(stripped):
        val = m.group(0)
        if val.isdigit() and len(val) == 1 and int(val) < 2:
            continue
        low = val.lower()
        if low not in seen:
            seen.add(low)
            entities.append(val)

    for m in _ACRONYM_RE.finditer(stripped):
        val = m.group(0)
        if val in {"AND", "FOR", "THE", "NOT", "CAN", "HOW", "WHY", "ARE", "WITH"}:
            continue
        if val not in seen:
            seen.add(val)
            entities.append(val)

    return entities


def extract_numeric_tokens(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for m in _NUM_PCT_RE.finditer(text):
        tok = m.group(0).lower()
        # Ignore standalone citation markers handled separately.
        if tok in seen:
            continue
        seen.add(tok)
        found.append(tok)
    for m in _CODE_RE.finditer(text):
        tok = m.group(0).upper()
        if tok not in seen:
            seen.add(tok)
            found.append(tok)
    return found


def _normalize_dense(cosine: float) -> float:
    # Deterministic hash vectors yield modest positive cosines (~0.05..0.65).
    return max(0.0, min(1.0, (cosine - 0.04) / 0.52))


def grade_chunk(
    query: str,
    chunk: ChunkRecord,
    threshold: float,
    *,
    llm_override: LLMGradeOutput | None = None,
    active_query: str | None = None,
) -> GradedChunk:
    combined_text = f"{chunk.doc_code} {chunk.doc_title} {chunk.content}"
    low_text = combined_text.lower()

    # 1. Normalized dense component (0.40)
    dense_norm = _normalize_dense(chunk.vector_score)

    # 2. Content-token lexical coverage (0.25) computed first to guard incidental acronym matches.
    q_tokens = set(tokenize(query))
    c_tokens = set(tokenize(combined_text))
    if q_tokens:
        overlap = len(q_tokens & c_tokens) / len(q_tokens)
    else:
        overlap = 0.0

    # If a query rewrite expanded synonyms, credit genuine expanded-term lexical matches modestly.
    expanded_overlap = overlap
    if active_query and active_query.strip() != query.strip():
        aq_tokens = set(tokenize(active_query))
        if aq_tokens:
            expanded_overlap = max(overlap, len(aq_tokens & c_tokens) / max(1, len(q_tokens)))
            expanded_overlap = min(1.0, expanded_overlap)

    # 3. Exact entity / code / number overlap component (0.35), dampened when overall query overlap is weak.
    entities = extract_key_entities(query)
    matched_entities: list[str] = []
    if entities:
        for ent in entities:
            ent_low = ent.lower()
            if re.search(rf"(?<![a-z0-9]){re.escape(ent_low)}(?![a-z0-9])", low_text):
                matched_entities.append(ent)
        raw_entity_ratio = len(matched_entities) / len(entities)
    else:
        raw_entity_ratio = 0.40

    # Prevent a single generic acronym (e.g. "SLA") from elevating an out-of-scope query.
    has_exact_code = any("-" in ent for ent in matched_entities)
    coverage_gate = 1.0 if has_exact_code else min(1.0, expanded_overlap / 0.35)
    entity_ratio = raw_entity_ratio * coverage_gate

    raw_score = (0.40 * dense_norm) + (0.35 * entity_ratio) + (0.25 * min(1.0, expanded_overlap * 1.15))
    if chunk.lexical_score >= 2.0 and (has_exact_code or expanded_overlap >= 0.45):
        raw_score = min(1.0, raw_score + 0.14)
    elif chunk.lexical_score >= 0.4 and expanded_overlap >= 0.38:
        raw_score = min(1.0, raw_score + 0.06)

    injection_signals = detect_prompt_injection(chunk.content)
    untrusted_injection = bool(injection_signals)
    if untrusted_injection:
        # Untrusted chunks must never bypass policy gates via embedded instructions.
        raw_score = min(raw_score * 0.42, max(0.0, threshold - 0.14))

    if llm_override is not None and not untrusted_injection:
        if llm_override.grade == "relevant":
            raw_score = max(raw_score, threshold + 0.04)
        elif llm_override.grade == "irrelevant":
            raw_score = min(raw_score, max(0.0, threshold - 0.22))

    score = round(max(0.0, min(1.0, raw_score)), 3)
    weak_floor = max(0.24, threshold - 0.18)

    if untrusted_injection:
        grade = "IRRELEVANT"
        reason = f"Untrusted prompt injection detected ({', '.join(injection_signals)}); penalized below gate."
    elif score >= threshold:
        grade = "RELEVANT"
        if matched_entities:
            reason = f"Matched {', '.join(matched_entities[:4])} with {int(overlap * 100)}% token coverage."
        else:
            reason = f"Strong dense ({dense_norm:.2f}) and lexical ({overlap:.2f}) alignment."
    elif score >= weak_floor:
        grade = "WEAK"
        missing = [e for e in entities if e not in matched_entities]
        if missing:
            reason = f"Partial context; missing exact constraints: {', '.join(missing[:3])}."
        else:
            reason = f"Below threshold {threshold:.2f} (score {score:.2f}); needs richer evidence."
    else:
        grade = "IRRELEVANT"
        reason = f"Low semantic ({dense_norm:.2f}) and lexical ({overlap:.2f}) match against query."

    if llm_override is not None and not untrusted_injection:
        reason = f"{reason} [LLM: {llm_override.reason}]"

    return GradedChunk(
        id=chunk.id,
        doc_id=chunk.doc_id,
        doc_code=chunk.doc_code,
        doc_title=chunk.doc_title,
        category=chunk.category,
        chunk_index=chunk.chunk_index,
        content=chunk.content,
        vector_score=round(chunk.vector_score, 4),
        lexical_score=round(chunk.lexical_score, 4),
        rrf_score=round(chunk.rrf_score, 6),
        dense_component=round(dense_norm, 3),
        entity_component=round(entity_ratio, 3),
        lexical_component=round(overlap, 3),
        relevance_score=score,
        grade=grade,
        matched_entities=matched_entities,
        reason=reason,
        untrusted_injection=untrusted_injection,
        injection_signals=injection_signals,
    )


async def optional_llm_grade(
    query: str,
    chunk: ChunkRecord,
    settings: Settings,
) -> LLMGradeOutput | None:
    """Optional Pydantic-validated LLM grader; returns None on missing key or any failure."""
    prompt = (
        "Classify if this document chunk helps answer the question. "
        'Respond strictly as JSON: {"grade":"relevant|partial|irrelevant","reason":"short factual reason"}.\n'
        f"Question: {query}\n"
        f"Chunk ({chunk.doc_code}): {chunk.content[:900]}"
    )
    raw_json = await _call_optional_json_llm(prompt, settings)
    if not raw_json:
        return None
    try:
        return LLMGradeOutput.model_validate_json(raw_json)
    except Exception:
        return None


async def _call_optional_json_llm(prompt: str, settings: Settings) -> str | None:
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            if settings.gemini_api_key:
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{settings.gemini_model}:generateContent?key={settings.gemini_api_key}"
                )
                payload = {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
                }
                resp = await client.post(url, json=payload)
                if resp.status_code != 200:
                    return None
                data = resp.json()
                return data["candidates"][0]["content"]["parts"][0]["text"]

            if settings.openai_api_key:
                resp = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                    json={
                        "model": settings.openai_model,
                        "temperature": 0.0,
                        "response_format": {"type": "json_object"},
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()
                return data["choices"][0]["message"]["content"]
    except Exception:
        return None
    return None


def split_sentences(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip()]
    return parts


def _strip_citations(sentence: str) -> str:
    return re.sub(r"\[[A-Z0-9_-]+\]", "", sentence).strip()


def verify_answer_grounding(
    answer: str,
    evidence_chunks: list[GradedChunk],
    *,
    simulated_drift_injected: bool = False,
) -> HallucinationReport:
    """Verify every sentence in draft answer against relevant chunks, enforcing verbatim numbers/codes."""
    trusted_chunks = [c for c in evidence_chunks if c.grade == "RELEVANT" and not c.untrusted_injection]
    sentences = split_sentences(answer)
    if not sentences:
        return HallucinationReport(
            checked=True,
            passed=False,
            total_claims=0,
            supported_claims=0,
            unsupported_claims=0,
            claims=[],
            simulated_drift_injected=simulated_drift_injected,
        )

    evidence_pool_text = " ".join(f"{c.doc_code} {c.content}" for c in trusted_chunks)
    evidence_low = evidence_pool_text.lower()
    evidence_tokens = set(tokenize(evidence_pool_text))

    claims: list[ClaimVerification] = []
    supported = 0
    unsupported = 0

    for sent in sentences:
        # Ignore our own transparent note added after revision or citation-only fragments.
        if sent.lower().startswith("note:") and "removed" in sent.lower():
            continue

        clean_sent = _strip_citations(sent)
        if not clean_sent or len(clean_sent) < 4:
            continue
        cited = re.findall(r"\[([A-Z0-9_-]+)\]", sent)
        s_tokens = set(tokenize(clean_sent))
        # Ignore boilerplate citation lead-in words when computing overlap.
        s_tokens -= {"source", "sources", "according", "states", "policy", "document"}
        overlap = (len(s_tokens & evidence_tokens) / len(s_tokens)) if s_tokens else 0.0

        num_tokens = extract_numeric_tokens(clean_sent)
        unverified: list[str] = []
        for tok in num_tokens:
            # Strict non-alphanumeric boundaries prevent "5%" matching "15%" or "2" matching "20".
            pattern = rf"(?<![a-z0-9.]){re.escape(tok.lower())}(?![a-z0-9%])"
            if re.search(pattern, evidence_low) is None:
                unverified.append(tok)

        if not trusted_chunks:
            status = "UNSUPPORTED"
            reason = "No relevant trusted chunks available to ground this sentence."
        elif unverified:
            status = "UNSUPPORTED"
            reason = f"Unverified numeric/code token(s) absent from cited evidence: {', '.join(unverified)}."
        elif overlap >= 0.50:
            status = "SUPPORTED"
            reason = f"Verified against evidence ({int(overlap * 100)}% lexical overlap; all numbers verbatim)."
        else:
            status = "UNSUPPORTED"
            reason = f"Insufficient grounding overlap ({int(overlap * 100)}% < 50% required)."

        if status == "SUPPORTED":
            supported += 1
        else:
            unsupported += 1

        claims.append(
            ClaimVerification(
                sentence=sent,
                status=status,
                overlap_score=round(overlap, 3),
                cited_doc_codes=cited,
                numeric_tokens=num_tokens,
                unverified_tokens=unverified,
                reason=reason,
            )
        )

    total = supported + unsupported
    passed = total > 0 and unsupported == 0 and bool(trusted_chunks)
    return HallucinationReport(
        checked=True,
        passed=passed,
        total_claims=total,
        supported_claims=supported,
        unsupported_claims=unsupported,
        stripped_claims=[],
        claims=claims,
        simulated_drift_injected=simulated_drift_injected,
    )


def serialize_json_safe(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=True, sort_keys=False)
