import pymupdf
import pytest

from src.chunking import chunk_pages
from src.pdf_processor import extract_pdf_pages
from src.retrieval import SemanticVectorStore


def test_pdf_extraction_preserves_page_metadata(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    document = pymupdf.open()
    first = document.new_page()
    first.insert_text((72, 72), "First page text")
    second = document.new_page()
    second.insert_text((72, 72), "Second page text")
    document.save(pdf_path)
    document.close()

    pages = extract_pdf_pages(pdf_path)

    assert [page.page_number for page in pages] == [1, 2]
    assert pages[0].text == "First page text"
    assert pages[1].text == "Second page text"


def test_chunking_respects_size_and_overlap():
    from src.pdf_processor import PDFPage

    chunks = chunk_pages(
        [PDFPage("source.pdf", 1, "abcdefghijklmno")],
        chunk_size=6,
        overlap=2,
    )

    assert [chunk.text for chunk in chunks] == ["abcdef", "efghij", "ijklmn", "mno"]
    assert all(chunk.page_number == 1 for chunk in chunks)


def test_semantic_vector_store_uses_langchain(monkeypatch):
    class FakeEmbeddings:
        pass

    class FakeChroma:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.documents = []

        def add_documents(self, documents):
            self.documents = documents

        def similarity_search_with_relevance_scores(self, query, k):
            return [(self.documents[0], 0.9)]

    monkeypatch.setattr(
        "src.retrieval.HuggingFaceEmbeddings",
        lambda **kwargs: FakeEmbeddings(),
    )
    monkeypatch.setattr("src.retrieval.Chroma", FakeChroma)
    chunk = __import__("src.chunking", fromlist=["DocumentChunk"]).DocumentChunk(
        "data/thinkpython2.pdf",
        23,
        0,
        "A program is a sequence of instructions.",
    )

    store = SemanticVectorStore([chunk])
    results = store.similarity_search("What is a program?", top_k=1)

    assert results[0].chunk.page_number == 23
    assert results[0].score == 0.9
