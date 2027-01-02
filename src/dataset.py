"""Dataset loading and validation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pymupdf


REQUIRED_FIELDS = {
    "question_id",
    "question",
    "expected_answer",
    "source_document",
    "relevant_pages",
    "relevant_passage",
    "answerable",
}


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)
    if not isinstance(dataset, list):
        raise ValueError("Dataset must be a JSON array")
    validate_dataset(dataset)
    return dataset


def validate_dataset(dataset: list[dict[str, Any]]) -> None:
    if len(dataset) < 30:
        raise ValueError("Dataset must contain at least 30 records")

    ids: set[str] = set()
    unanswerable_count = 0
    for index, record in enumerate(dataset):
        missing = REQUIRED_FIELDS - set(record)
        if missing:
            raise ValueError(f"Record {index} is missing fields: {sorted(missing)}")
        question_id = record["question_id"]
        if question_id in ids:
            raise ValueError(f"Duplicate question_id: {question_id}")
        ids.add(question_id)
        if not record["answerable"]:
            unanswerable_count += 1
            if record["relevant_pages"] or record["relevant_passage"]:
                raise ValueError(f"{question_id} is unanswerable but has relevance metadata")
        elif not record["relevant_pages"] or not record["relevant_passage"]:
            raise ValueError(f"{question_id} is answerable but lacks relevance metadata")
    if unanswerable_count == 0:
        raise ValueError("Dataset must contain at least one deliberately unanswerable record")


def validate_dataset_against_pdf(
    dataset: list[dict[str, Any]], pdf_path: str | Path
) -> None:
    pdf = pymupdf.open(str(pdf_path))
    try:
        normalizer = lambda text: re.sub(r"\s+", " ", text).strip()
        for record in dataset:
            if not record["answerable"]:
                continue
            page_text = " ".join(
                normalizer(pdf[page_number - 1].get_text())
                for page_number in record["relevant_pages"]
            )
            if normalizer(record["relevant_passage"]) not in page_text:
                raise ValueError(
                    f"{record['question_id']} passage was not found on "
                    f"pages {record['relevant_pages']}"
                )
    finally:
        pdf.close()
