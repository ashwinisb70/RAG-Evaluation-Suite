import json

import pymupdf
import pytest

from src.dataset import load_dataset, validate_dataset, validate_dataset_against_pdf


def test_repository_dataset_is_valid_and_grounded():
    dataset = load_dataset("data/evaluation_dataset.json")
    assert len(dataset) >= 30
    assert sum(record["answerable"] for record in dataset) >= 30
    assert any(not record["answerable"] for record in dataset)
    validate_dataset_against_pdf(dataset, "data/thinkpython2.pdf")


def test_dataset_validation_requires_minimum_and_unanswerable_record():
    records = [{"question_id": str(index)} for index in range(30)]
    with pytest.raises(ValueError):
        validate_dataset(records)

    complete = {
        "question_id": "q1",
        "question": "Q?",
        "expected_answer": "A",
        "source_document": "data/thinkpython2.pdf",
        "relevant_pages": [1],
        "relevant_passage": "A",
        "answerable": True,
    }
    with pytest.raises(ValueError):
        validate_dataset([complete] * 30)


def test_dataset_validation_rejects_unanswerable_relevance_metadata():
    records = []
    for index in range(30):
        record = {
            "question_id": f"q{index}",
            "question": "Q?",
            "expected_answer": "A",
            "source_document": "data/thinkpython2.pdf",
            "relevant_pages": [1],
            "relevant_passage": "A",
            "answerable": True,
        }
        records.append(record)
    records[-1]["answerable"] = False
    records[-1]["relevant_pages"] = []
    records[-1]["relevant_passage"] = ""
    validate_dataset(records)


def test_dataset_passage_must_exist_on_declared_pdf_page(tmp_path):
    pdf_path = tmp_path / "source.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Grounded passage.")
    document.save(pdf_path)
    document.close()

    dataset = [
        {
            "question_id": f"q{index}",
            "question": "Q?",
            "expected_answer": "A",
            "source_document": "source.pdf",
            "relevant_pages": [1],
            "relevant_passage": "Grounded passage.",
            "answerable": True,
        }
        for index in range(30)
    ]
    validate_dataset_against_pdf(dataset, pdf_path)

    dataset[0]["relevant_passage"] = "Invented passage."
    with pytest.raises(ValueError):
        validate_dataset_against_pdf(dataset, pdf_path)
