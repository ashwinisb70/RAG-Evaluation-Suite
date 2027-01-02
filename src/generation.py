"""Configurable context-grounded answer generators."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Protocol

import requests


UNANSWERABLE_RESPONSE = (
    "I cannot answer this from the supplied textbook; the answer is not contained "
    "in the retrieved document context."
)


@dataclass(frozen=True)
class GeneratedAnswer:
    answer: str
    provider: str
    citations: list[dict[str, object]]


class AnswerGenerator(Protocol):
    def generate(
        self,
        question: str,
        context: str,
        citations: list[dict[str, object]],
    ) -> GeneratedAnswer: ...


class DeterministicAnswerGenerator:
    provider = "deterministic"

    def generate(
        self,
        question: str,
        context: str,
        citations: list[dict[str, object]],
    ) -> GeneratedAnswer:
        if not context.strip():
            answer = UNANSWERABLE_RESPONSE
        else:
            sentences = [
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?])\s+", context)
                if sentence.strip()
            ]
            question_terms = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
            ranked = sorted(
                sentences,
                key=lambda sentence: len(
                    question_terms
                    & set(re.findall(r"[a-z0-9]{3,}", sentence.lower()))
                ),
                reverse=True,
            )
            answer = ranked[0] if ranked else context[:500]
            answer = answer[:750]
        return GeneratedAnswer(answer=answer, provider=self.provider, citations=citations)


class OllamaAnswerGenerator:
    provider = "ollama"

    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = os.getenv("OLLAMA_MODEL", "llama3.2")

    def generate(
        self,
        question: str,
        context: str,
        citations: list[dict[str, object]],
    ) -> GeneratedAnswer:
        prompt = _prompt(question, context)
        response = requests.post(
            f"{self.base_url.rstrip('/')}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        answer = response.json().get("response", "").strip()
        if not answer:
            raise RuntimeError("Ollama returned an empty answer")
        return GeneratedAnswer(answer=answer, provider=self.provider, citations=citations)


class GroqAnswerGenerator:
    provider = "groq"

    def __init__(self) -> None:
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is required for the Groq provider")
        self.model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    def generate(
        self,
        question: str,
        context: str,
        citations: list[dict[str, object]],
    ) -> GeneratedAnswer:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "Answer only from the supplied context."},
                    {"role": "user", "content": _prompt(question, context)},
                ],
                "temperature": 0,
            },
            timeout=120,
        )
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"].strip()
        return GeneratedAnswer(answer=answer, provider=self.provider, citations=citations)


def build_generator(provider: str | None = None) -> AnswerGenerator:
    selected = (provider or os.getenv("RAG_GENERATION_PROVIDER", "deterministic")).lower()
    if selected == "ollama":
        return OllamaAnswerGenerator()
    if selected == "groq":
        return GroqAnswerGenerator()
    if selected == "deterministic":
        return DeterministicAnswerGenerator()
    raise ValueError(f"Unknown generation provider: {selected}")


def _prompt(question: str, context: str) -> str:
    return (
        "Use only the supplied context to answer the question. "
        "If the context does not contain the answer, say so explicitly.\n\n"
        f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
    )
