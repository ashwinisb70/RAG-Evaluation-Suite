from src.chunking import DocumentChunk
from src.generation import DeterministicAnswerGenerator
from src.rag_pipeline import RAGPipeline
from src.retrieval import RetrievedChunk


class FakeSemanticVectorStore:
    def __init__(self, chunks):
        self.chunks = chunks

    def similarity_search(self, query, top_k=5):
        return [
            RetrievedChunk(chunk=self.chunks[0], score=0.8),
            RetrievedChunk(chunk=self.chunks[1], score=0.1),
        ][:top_k]


def test_pipeline_returns_citations_and_context_grounded_answer():
    chunk = DocumentChunk(
        source_document="data/thinkpython2.pdf",
        page_number=23,
        chunk_index=0,
        text="A program is a sequence of instructions that specifies how to perform a computation.",
    )
    pipeline = RAGPipeline(
        FakeSemanticVectorStore([chunk, chunk]),
        DeterministicAnswerGenerator(),
        top_k=1,
    )

    result = pipeline.answer("What is a program?")

    assert "sequence" in result.answer
    assert result.citations[0]["page_number"] == 23
    assert result.citations[0]["source_document"] == "data/thinkpython2.pdf"


def test_pipeline_falls_back_for_no_usable_context():
    chunk = DocumentChunk(
        source_document="data/thinkpython2.pdf",
        page_number=23,
        chunk_index=0,
        text="A program is a sequence of instructions.",
    )
    pipeline = RAGPipeline(
        FakeSemanticVectorStore([chunk, chunk]),
        DeterministicAnswerGenerator(),
        top_k=1,
        similarity_threshold=0.99,
    )

    result = pipeline.answer("What is the author's favorite color?")

    assert "cannot answer" in result.answer.lower()
    assert result.citations == []


def test_pipeline_answerability_does_not_use_ground_truth_label():
    chunk = DocumentChunk(
        source_document="data/thinkpython2.pdf",
        page_number=23,
        chunk_index=0,
        text="A program is a sequence of instructions.",
    )
    pipeline = RAGPipeline(
        FakeSemanticVectorStore([chunk, chunk]),
        DeterministicAnswerGenerator(),
        top_k=1,
        similarity_threshold=0.99,
    )

    result = pipeline.answer("What is the author's favorite color?")

    assert "cannot answer" in result.answer.lower()
    assert result.citations == []
    assert result.answerability_detected is False
