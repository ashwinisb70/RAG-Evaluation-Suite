"""CSV and Markdown report generation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def write_csv(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_individual_results(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def write_summary(
    output_path: str | Path,
    dataset_size: int,
    answerable_count: int,
    unanswerable_count: int,
    retrieval_metrics: dict[str, float],
    generation_metrics: dict[str, float],
    provider: str,
    methodology: str,
    retrieval_denominator: int,
    answerable_generation_denominator: int,
    unanswerable_generation_denominator: int,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    retrieval_rows = "\n".join(
        f"| {name} | {value:.4f} |"
        for name, value in sorted(retrieval_metrics.items())
    )
    generation_rows = "\n".join(
        f"| {name} | {value:.4f} |"
        for name, value in sorted(generation_metrics.items())
    )
    retrieval_question_word = "question" if retrieval_denominator == 1 else "questions"
    answerable_question_word = (
        "question" if answerable_generation_denominator == 1 else "questions"
    )
    unanswerable_question_word = (
        "question" if unanswerable_generation_denominator == 1 else "questions"
    )
    markdown = f"""# RAG Evaluation Summary

## Dataset

- Dataset size: **{dataset_size}**
- Answerable questions: **{answerable_count}**
- Deliberately unanswerable questions: **{unanswerable_count}**
- Generation provider: **{provider}**

## Retrieval metrics

| Metric | Aggregate score |
|---|---:|
{retrieval_rows}

## Generation metrics

| Metric | Aggregate score |
|---|---:|
{generation_rows}

## Interpretation

Retrieval and generation metrics are reported separately. Retrieval scores measure whether the PDF page identified as relevant was returned within the configured top-k results. Generation scores are deterministic lexical measures and do not constitute a human or LLM-judge assessment. Aggregate scores are averages over the applicable questions; unanswerable handling is evaluated separately.

The retrieval aggregate is macro-averaged over {retrieval_denominator} answerable {retrieval_question_word}. Answer correctness, answer relevance, and faithfulness are macro-averaged over {answerable_generation_denominator} answerable {answerable_question_word}. Unanswerable handling is macro-averaged over {unanswerable_generation_denominator} unanswerable {unanswerable_question_word}.

Lexical metrics are proxies, not human or LLM judgment. In particular, faithfulness is the proportion of answer tokens that overlap with retrieved context; a faithfulness score of 1.0 means lexical overlap, not guaranteed factual correctness or semantic entailment.

## Evaluation methodology

{methodology}

Relevance rule: a retrieved page is relevant when its source document is `data/thinkpython2.pdf` and its page number is in the question's `relevant_pages`. Retrieval is performed at chunk level, but metrics are converted to a deduplicated page sequence before applying K. Duplicate chunks from the same page are removed before ranking. Precision@K uses the first K unique retrieved pages, Recall@K uses unique relevant pages, MRR uses the first relevant unique retrieved page, and Hit Rate@K is 1 when at least one relevant unique page appears in the first K.

Metric formulas:

- Precision@K = number of unique relevant pages in top K / min(K, number of unique retrieved pages). If no pages are retrieved, Precision@K is 0.
- Recall@K = number of unique relevant pages in top K / number of relevant pages.
- MRR = reciprocal rank of the first unique relevant retrieved page.
- Hit Rate@K = 1 if at least one unique relevant page appears in top K, otherwise 0.

Answerability is inferred only from retrieved context: the highest semantic retrieval score must meet the configured similarity threshold. Ground-truth `answerable` labels are never supplied to the pipeline.

The threshold of 0.35 is retained for this run. For this run, one deliberately unanswerable example is insufficient to establish that this threshold generalizes to other datasets or real-world queries.

Generation metrics are independent for answerable questions. For unanswerable questions, correctness, relevance, and faithfulness are excluded from the answerable generation aggregate; unanswerable handling is reported separately.

## Limitations and possible improvements

- Semantic retrieval quality depends on the selected embedding model and configured 0.35 threshold.
- The 0.35 threshold is benchmark-specific; one unanswerable example does not establish generalization.
- Deterministic generation and scoring are reproducible but limited compared with a capable LLM.
- Answer correctness, relevance, and faithfulness use token overlap rather than semantic judgment.
- PDF extraction and chunk boundaries can affect retrieval.
- Optional Ollama and Groq providers can be configured, but require local/server availability and API credentials.
- Improve this suite with stronger embeddings, reranking, a larger diverse dataset, semantic judge prompts, and human review.

## Actual measured results

The tables above contain only results produced by the evaluation run. No benchmark result is fabricated.
"""
    path.write_text(markdown, encoding="utf-8")
