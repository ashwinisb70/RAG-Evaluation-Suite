import json

import pymupdf
import pytest

from src.generation import DeterministicAnswerGenerator
from src.evaluation_runner import run_evaluation


def _make_dataset():
    records = []
    for index in range(30):
        record = {
            "question_id": f"q{index}",
            "question": "What is a program?",
            "expected_answer": "A program is a sequence of instructions.",
            "source_document": "data/thinkpython2.pdf",
            "relevant_pages": [1],
            "relevant_passage": "A program is a sequence of instructions.",
            "answerable": True,
        }
        records.append(record)
    records[-1]["question"] = "What is the author's favorite color?"
    records[-1]["expected_answer"] = "The textbook does not provide it."
    records[-1]["answerable"] = False
    records[-1]["relevant_pages"] = []
    records[-1]["relevant_passage"] = ""
    return records


def test_evaluation_runner_creates_all_outputs(tmp_path):
    dataset_path = tmp_path / "dataset.json"
    pdf_path = tmp_path / "source.pdf"
    dataset_path.write_text(json.dumps(_make_dataset()), encoding="utf-8")
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "A program is a sequence of instructions.")
    document.save(pdf_path)
    document.close()

    rows, retrieval, generation = run_evaluation(
        dataset_path,
        pdf_path,
        tmp_path / "results.csv",
        tmp_path / "results.json",
        tmp_path / "summary.md",
        top_k=2,
        provider="deterministic",
    )

    assert len(rows) == 30
    assert (tmp_path / "results.csv").exists()
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "summary.md").exists()
    assert "mrr" in retrieval
    assert "answer_correctness" in generation


def test_evaluation_runner_handles_invalid_dataset(tmp_path):
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text("{}", encoding="utf-8")
    pdf_path = tmp_path / "source.pdf"
    document = pymupdf.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    with pytest.raises(ValueError):
        run_evaluation(
            dataset_path,
            pdf_path,
            tmp_path / "results.csv",
            tmp_path / "results.json",
            tmp_path / "summary.md",
        )


def test_evaluation_runner_does_not_hide_inference_failure(tmp_path, monkeypatch):
    dataset = _make_dataset()

    class FailingVectorStore:
        def similarity_search(self, query, top_k=5):
            raise RuntimeError("inference unavailable")

    monkeypatch.setattr("src.evaluation_runner.load_dataset", lambda path: dataset)
    monkeypatch.setattr(
        "src.evaluation_runner.validate_dataset_against_pdf",
        lambda dataset, pdf_path: None,
    )
    monkeypatch.setattr(
        "src.evaluation_runner.extract_pdf_pages",
        lambda pdf_path: [],
    )
    monkeypatch.setattr(
        "src.evaluation_runner.chunk_pages",
        lambda pages: [],
    )
    monkeypatch.setattr(
        "src.evaluation_runner.create_semantic_vector_store",
        lambda chunks: FailingVectorStore(),
    )
    monkeypatch.setattr(
        "src.evaluation_runner.build_generator",
        lambda provider: DeterministicAnswerGenerator(),
    )

    with pytest.raises(RuntimeError, match="inference unavailable"):
        run_evaluation(
            tmp_path / "dataset.json",
            tmp_path / "source.pdf",
            tmp_path / "results.csv",
            tmp_path / "results.json",
            tmp_path / "summary.md",
        )

    assert not (tmp_path / "results.csv").exists()
    assert not (tmp_path / "results.json").exists()
    assert not (tmp_path / "summary.md").exists()
