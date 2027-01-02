from src.evaluation import (
    generation_metrics,
    hit_rate_at_k,
    reciprocal_rank,
    recall_at_k,
    precision_at_k,
)
from src.rag_pipeline import RAGResult
from src.evaluation import retrieval_metrics


def test_retrieval_metrics():
    assert precision_at_k([2, 3, 5], {2, 5}, 3) == 2 / 3
    assert recall_at_k([2, 3, 5], {2, 5}, 3) == 1.0
    assert reciprocal_rank([3, 2, 5], {2, 5}) == 0.5
    assert hit_rate_at_k([3, 2, 5], {2, 5}, 2) == 1.0


def test_duplicate_chunks_from_same_page_and_fewer_than_k_results():
    assert precision_at_k([7, 7, 9], {7}, 5) == 0.5
    assert recall_at_k([7, 7, 9], {7, 9}, 5) == 1.0
    assert reciprocal_rank([7, 7, 9], {7}) == 1.0
    assert hit_rate_at_k([7, 7, 9], {7}, 5) == 1.0


def test_k_is_applied_after_page_deduplication():
    assert precision_at_k([7, 7, 9, 8], {9}, 2) == 0.5
    assert recall_at_k([7, 7, 9, 8], {9}, 2) == 1.0
    assert reciprocal_rank([7, 7, 9, 8], {9}) == 0.5
    assert hit_rate_at_k([7, 7, 9, 8], {9}, 2) == 1.0


def test_k_rejects_non_positive_values():
    for metric in (precision_at_k, recall_at_k, hit_rate_at_k):
        try:
            metric([1], {1}, 0)
        except ValueError:
            continue
        raise AssertionError(f"{metric.__name__} did not reject k=0")


def test_retrieval_metrics_for_empty_relevance():
    assert precision_at_k([1], set(), 1) == 0.0
    assert recall_at_k([1], set(), 1) == 0.0
    assert reciprocal_rank([1], set()) == 0.0
    assert hit_rate_at_k([1], set(), 1) == 0.0


def test_precision_uses_min_k_and_retrieved_count_denominator():
    assert precision_at_k([4], {4}, 5) == 1.0


def test_generation_metrics_are_deterministic():
    metrics = generation_metrics(
        answer="A program is a sequence of instructions.",
        question="What is a program?",
        reference_answer="A program is a sequence of instructions.",
        retrieved_context="A program is a sequence of instructions.",
        answerable=True,
    )
    assert metrics["answer_correctness"] == 1.0
    assert metrics["faithfulness"] == 1.0
    assert metrics["unanswerable_handling"] == 0.0


def test_unanswerable_handling_requires_explicit_refusal():
    metrics = generation_metrics(
        answer="I cannot answer this from the supplied textbook.",
        question="What is the author's favorite color?",
        reference_answer="The textbook does not provide it.",
        retrieved_context="",
        answerable=False,
    )
    assert metrics["unanswerable_handling"] == 1.0
    assert metrics["answer_correctness"] == 0.0
    assert metrics["answer_relevance"] == 0.0
    assert metrics["faithfulness"] == 0.0


def test_retrieval_metrics_accept_rag_result():
    class Chunk:
        page_number = 7

    class Item:
        chunk = Chunk()

    result = RAGResult(
        answer="A",
        provider="test",
        retrieved_chunks=[Item()],
        citations=[],
        answerability_detected=True,
        best_retrieval_score=1.0,
    )
    assert retrieval_metrics(result, {7}, 5)["mrr"] == 1.0
