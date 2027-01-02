"""Modular RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from src.generation import AnswerGenerator, GeneratedAnswer
from src.retrieval import RetrievedChunk, SemanticVectorStore


@dataclass(frozen=True)
class RAGResult:
    answer: str
    provider: str
    retrieved_chunks: list[RetrievedChunk]
    citations: list[dict[str, object]]
    answerability_detected: bool
    best_retrieval_score: float


class RAGPipeline:
    def __init__(
        self,
        vector_store: SemanticVectorStore,
        generator: AnswerGenerator,
        top_k: int = 5,
        similarity_threshold: float = 0.35,
    ) -> None:
        self.vector_store = vector_store
        self.generator = generator
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def answer(self, question: str) -> RAGResult:
        retrieved = self.vector_store.similarity_search(question, top_k=self.top_k)
        best_retrieval_score = max(
            (item.score for item in retrieved),
            default=0.0,
        )
        answerability_detected = best_retrieval_score >= self.similarity_threshold
        usable = retrieved if answerability_detected else []
        context = "\n\n".join(item.chunk.text for item in usable)
        citations = [
            {
                "source_document": item.chunk.source_document,
                "page_number": item.chunk.page_number,
                "retrieval_score": item.score,
            }
            for item in usable
        ]
        generated: GeneratedAnswer = self.generator.generate(
            question=question,
            context=context,
            citations=citations,
        )
        return RAGResult(
            answer=generated.answer,
            provider=generated.provider,
            retrieved_chunks=retrieved,
            citations=generated.citations,
            answerability_detected=answerability_detected,
            best_retrieval_score=best_retrieval_score,
        )
