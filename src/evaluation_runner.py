"""Evaluation runner for all questions in the dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.chunking import chunk_pages
from src.dataset import load_dataset, validate_dataset_against_pdf
from src.evaluation import aggregate_metrics, generation_metrics, retrieval_metrics
from src.generation import build_generator
from src.pdf_processor import extract_pdf_pages
from src.rag_pipeline import RAGPipeline
from src.reporting import write_csv, write_individual_results, write_summary
from src.retrieval import create_semantic_vector_store


def run_evaluation(
    dataset_path: str | Path,
    pdf_path: str | Path,
    csv_path: str | Path,
    json_path: str | Path,
    summary_path: str | Path,
    top_k: int = 5,
    provider: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, float]]:
    dataset = load_dataset(dataset_path)
    validate_dataset_against_pdf(dataset, pdf_path)
    pages = extract_pdf_pages(pdf_path)
    chunks = chunk_pages(pages)
    vector_store = create_semantic_vector_store(chunks)
    pipeline = RAGPipeline(
        vector_store=vector_store,
        generator=build_generator(provider),
        top_k=top_k,
    )

    rows: list[dict[str, Any]] = []
    retrieval_rows: list[dict[str, object]] = []
    answerable_generation_rows: list[dict[str, object]] = []
    unanswerable_generation_rows: list[dict[str, object]] = []
    for record in dataset:
        try:
            rag_result = pipeline.answer(record["question"])
            retrieved_context = "\n\n".join(
                item.chunk.text for item in rag_result.retrieved_chunks
            )
            metrics = retrieval_metrics(
                rag_result,
                set(record["relevant_pages"]),
                top_k,
                record["source_document"],
            )
            gen_metrics = generation_metrics(
                answer=rag_result.answer,
                question=record["question"],
                reference_answer=record["expected_answer"],
                retrieved_context=retrieved_context,
                answerable=record["answerable"],
            )
            row: dict[str, Any] = {
                "question_id": record["question_id"],
                "question": record["question"],
                "expected_answer": record["expected_answer"],
                "generated_answer": rag_result.answer,
                "answerable": record["answerable"],
                "relevant_pages": json_list(record["relevant_pages"]),
                "retrieved_pages": json_list(
                    [item.chunk.page_number for item in rag_result.retrieved_chunks]
                ),
                "retrieved_passages": json_list(
                    [item.chunk.text for item in rag_result.retrieved_chunks]
                ),
                "citations": json_list(rag_result.citations),
                "provider": rag_result.provider,
                "answerability_detected": rag_result.answerability_detected,
                "best_retrieval_score": rag_result.best_retrieval_score,
                "error": "",
                **metrics,
                **gen_metrics,
            }
            rows.append(row)
            if record["answerable"]:
                retrieval_rows.append(metrics)
            if record["answerable"]:
                answerable_generation_rows.append(gen_metrics)
            else:
                unanswerable_generation_rows.append(
                    {"unanswerable_handling": gen_metrics["unanswerable_handling"]}
                )
        except Exception as error:
            rows.append(
                {
                    "question_id": record["question_id"],
                    "question": record["question"],
                    "expected_answer": record["expected_answer"],
                    "generated_answer": "",
                    "answerable": record["answerable"],
                    "relevant_pages": json_list(record["relevant_pages"]),
                    "retrieved_pages": "[]",
                    "retrieved_passages": "[]",
                    "citations": "[]",
                    "provider": provider or "deterministic",
                    "answerability_detected": False,
                    "best_retrieval_score": 0.0,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            raise RuntimeError(
                f"Evaluation failed for {record['question_id']}: {error}"
            ) from error

    retrieval_aggregate = aggregate_metrics(retrieval_rows)
    answerable_generation_aggregate = aggregate_metrics(answerable_generation_rows)
    answerable_generation_aggregate.pop("unanswerable_handling", None)
    unanswerable_generation_aggregate = aggregate_metrics(
        unanswerable_generation_rows
    )
    generation_aggregate = {
        **answerable_generation_aggregate,
        **unanswerable_generation_aggregate,
    }
    write_csv(rows, csv_path)
    write_individual_results(rows, json_path)
    write_summary(
        summary_path,
        dataset_size=len(dataset),
        answerable_count=sum(record["answerable"] for record in dataset),
        unanswerable_count=sum(not record["answerable"] for record in dataset),
        retrieval_metrics=retrieval_aggregate,
        generation_metrics=generation_aggregate,
        provider=rows[0]["provider"] if rows else provider or "deterministic",
        retrieval_denominator=len(retrieval_rows),
        answerable_generation_denominator=len(answerable_generation_rows),
        unanswerable_generation_denominator=len(unanswerable_generation_rows),
        methodology=(
            "The PDF was extracted page-by-page with PyMuPDF, split into overlapping "
            f"{900}-character chunks, embedded with "
            "sentence-transformers/all-MiniLM-L6-v2 using LangChain "
            "HuggingFaceEmbeddings, indexed in LangChain Chroma, and queried at "
            f"top-k={top_k}. "
            "Answerability is inferred from the highest retrieval relevance score "
            "using a 0.35 similarity threshold; ground-truth labels are not used "
            "during inference. "
            "The configured generation provider answered from retrieved context. "
            "All generation metrics are deterministic lexical metrics."
        ),
    )
    return rows, retrieval_aggregate, generation_aggregate


def json_list(value: object) -> str:
    import json

    return json.dumps(value, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RAG evaluation suite")
    parser.add_argument("--dataset", default="data/evaluation_dataset.json")
    parser.add_argument("--pdf", default="data/thinkpython2.pdf")
    parser.add_argument("--csv", default="reports/evaluation_results.csv")
    parser.add_argument("--json", default="reports/evaluation_results.json")
    parser.add_argument("--summary", default="reports/evaluation_summary.md")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--provider", choices=["deterministic", "ollama", "groq"])
    args = parser.parse_args()
    run_evaluation(
        args.dataset,
        args.pdf,
        args.csv,
        args.json,
        args.summary,
        args.top_k,
        args.provider,
    )


if __name__ == "__main__":
    main()
