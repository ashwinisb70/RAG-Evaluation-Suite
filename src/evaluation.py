"""Deterministic retrieval and generation metrics."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from src.rag_pipeline import RAGResult


def precision_at_k(retrieved_pages: Iterable[int], relevant_pages: set[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    pages = _deduplicate_pages(retrieved_pages)[:k]
    denominator = min(k, len(pages))
    if denominator == 0:
        return 0.0
    return sum(page in relevant_pages for page in pages) / denominator


def recall_at_k(retrieved_pages: Iterable[int], relevant_pages: set[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant_pages:
        return 0.0
    retrieved = set(_deduplicate_pages(retrieved_pages)[:k])
    return len(retrieved & relevant_pages) / len(relevant_pages)


def reciprocal_rank(retrieved_pages: Iterable[int], relevant_pages: set[int]) -> float:
    for rank, page in enumerate(_deduplicate_pages(retrieved_pages), start=1):
        if page in relevant_pages:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(retrieved_pages: Iterable[int], relevant_pages: set[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant_pages:
        return 0.0
    return float(any(page in relevant_pages for page in _deduplicate_pages(retrieved_pages)[:k]))


def retrieval_metrics(
    result: RAGResult,
    relevant_pages: set[int],
    k: int,
    source_document: str | None = None,
) -> dict[str, float]:
    retrieved_pages = []
    for item in result.retrieved_chunks:
        if source_document is None or (
            Path(item.chunk.source_document).name == Path(source_document).name
        ):
            retrieved_pages.append(item.chunk.page_number)
    return {
        f"precision_at_{k}": precision_at_k(retrieved_pages, relevant_pages, k),
        f"recall_at_{k}": recall_at_k(retrieved_pages, relevant_pages, k),
        "mrr": reciprocal_rank(retrieved_pages, relevant_pages),
        f"hit_rate_at_{k}": hit_rate_at_k(retrieved_pages, relevant_pages, k),
    }


def token_f1(candidate: str, reference: str) -> float:
    candidate_tokens = _tokens(candidate)
    reference_tokens = _tokens(reference)
    if not candidate_tokens or not reference_tokens:
        return float(candidate_tokens == reference_tokens)
    common = Counter(candidate_tokens) & Counter(reference_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(candidate_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def answer_relevance(answer: str, question: str) -> float:
    answer_terms = set(_tokens(answer)) - _STOP_WORDS
    question_terms = set(_tokens(question)) - _STOP_WORDS
    if not answer_terms or not question_terms:
        return 0.0
    return len(answer_terms & question_terms) / len(answer_terms)


def context_faithfulness(answer: str, context: str) -> float:
    if not context.strip():
        return 0.0
    answer_tokens = set(_tokens(answer)) - _STOP_WORDS
    context_tokens = set(_tokens(context)) - _STOP_WORDS
    if not answer_tokens:
        return 0.0
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def unanswerable_handling(answer: str, answerable: bool) -> float:
    refusal = any(
        phrase in answer.lower()
        for phrase in (
            "cannot answer",
            "can't answer",
            "not contained",
            "does not provide",
            "not provided",
        )
    )
    return float(refusal if not answerable else not refusal)


def generation_metrics(
    answer: str,
    question: str,
    reference_answer: str,
    retrieved_context: str,
    answerable: bool,
) -> dict[str, float]:
    handling = unanswerable_handling(answer, answerable)
    if not answerable:
        return {
            "answer_correctness": 0.0,
            "answer_relevance": 0.0,
            "faithfulness": 0.0,
            "unanswerable_handling": handling,
        }
    return {
        "answer_correctness": token_f1(answer, reference_answer),
        "answer_relevance": answer_relevance(answer, question),
        "faithfulness": context_faithfulness(answer, retrieved_context),
        "unanswerable_handling": 0.0,
    }


def aggregate_metrics(rows: list[dict[str, object]]) -> dict[str, float]:
    numeric_keys = [
        key
        for key, value in rows[0].items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ] if rows else []
    aggregates: dict[str, float] = {}
    for key in numeric_keys:
        values = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
        aggregates[key] = sum(values) / len(values) if values else 0.0
    return aggregates


def _deduplicate_pages(pages: Iterable[int]) -> list[int]:
    unique_pages: list[int] = []
    seen: set[int] = set()
    for page in pages:
        if page not in seen:
            seen.add(page)
            unique_pages.append(page)
    return unique_pages


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
}
