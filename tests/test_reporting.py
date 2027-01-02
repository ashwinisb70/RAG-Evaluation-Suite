import csv
import json

from src.reporting import write_csv, write_individual_results, write_summary


def test_report_files_are_generated(tmp_path):
    rows = [{"question_id": "q1", "answer_correctness": 0.5}]
    csv_path = tmp_path / "results.csv"
    json_path = tmp_path / "results.json"
    summary_path = tmp_path / "summary.md"

    write_csv(rows, csv_path)
    write_individual_results(rows, json_path)
    write_summary(
        summary_path,
        dataset_size=30,
        answerable_count=29,
        unanswerable_count=1,
        retrieval_metrics={"mrr": 0.5},
        generation_metrics={"answer_correctness": 0.5},
        provider="deterministic",
        methodology="Test methodology.",
        retrieval_denominator=30,
        answerable_generation_denominator=29,
        unanswerable_generation_denominator=1,
    )

    with csv_path.open(encoding="utf-8", newline="") as file:
        assert list(csv.DictReader(file))[0]["question_id"] == "q1"
    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["question_id"] == "q1"
    summary = summary_path.read_text(encoding="utf-8")
    assert "Dataset size: **30**" in summary
    assert "| mrr | 0.5000 |" in summary
    assert "faithfulness is the proportion" in summary
    assert "one deliberately unanswerable" in summary
