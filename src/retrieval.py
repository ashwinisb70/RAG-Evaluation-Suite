"""Semantic retrieval using LangChain and Chroma."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.chunking import DocumentChunk


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: DocumentChunk
    score: float


class SemanticVectorStore:
    """LangChain-backed semantic vector store with in-memory Chroma storage."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build a vector store without chunks")
        self.chunks = chunks
        self.embedding_model = embedding_model
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        documents = [
            Document(
                page_content=chunk.text,
                metadata={
                    "source_document": chunk.source_document,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                },
            )
            for chunk in chunks
        ]
        self.vector_store = Chroma(
            collection_name="thinkpython_evaluation",
            embedding_function=self.embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.vector_store.add_documents(documents)

    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        scored_documents = self.vector_store.similarity_search_with_relevance_scores(
            query,
            k=top_k,
        )
        chunk_by_key = {
            (
                chunk.source_document,
                chunk.page_number,
                chunk.chunk_index,
            ): chunk
            for chunk in self.chunks
        }
        retrieved: list[RetrievedChunk] = []
        for document, score in scored_documents:
            metadata = document.metadata
            source_document = str(metadata.get("source_document", ""))
            page_number = int(metadata.get("page_number", 0))
            chunk_index = int(metadata.get("chunk_index", 0))
            chunk = chunk_by_key.get(
                (source_document, page_number, chunk_index)
            )
            if chunk is None:
                chunk = DocumentChunk(
                    source_document=source_document,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    text=document.page_content,
                )
            retrieved.append(RetrievedChunk(chunk=chunk, score=float(score)))
        return retrieved


def create_semantic_vector_store(
    chunks: list[DocumentChunk],
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> SemanticVectorStore:
    return SemanticVectorStore(chunks, embedding_model=embedding_model)
