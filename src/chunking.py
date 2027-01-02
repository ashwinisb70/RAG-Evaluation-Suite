"""Text chunking with source/page metadata."""

from __future__ import annotations

from dataclasses import dataclass

from src.pdf_processor import PDFPage


@dataclass(frozen=True)
class DocumentChunk:
    source_document: str
    page_number: int
    chunk_index: int
    text: str


def chunk_pages(
    pages: list[PDFPage],
    chunk_size: int = 900,
    overlap: int = 120,
) -> list[DocumentChunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be within chunk_size")

    chunks: list[DocumentChunk] = []
    for page in pages:
        page_chunks = []
        start = 0
        while start < len(page.text):
            end = min(start + chunk_size, len(page.text))
            text = page.text[start:end].strip()
            if text:
                page_chunks.append(text)
            if end == len(page.text):
                break
            start = end - overlap
        for chunk_index, text in enumerate(page_chunks):
            chunks.append(
                DocumentChunk(
                    source_document=page.source_document,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text=text,
                )
            )
    return chunks
