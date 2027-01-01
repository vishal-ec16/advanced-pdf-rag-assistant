
"""
Tests for the RAG evaluation report generator.
"""

import csv
import json
import tempfile

from pathlib import Path

from src.evaluation.evaluation_report import (
    EvaluationReportGenerator,
    EvaluationReportError,
)


def create_sample_results():

    return {
        "total_questions": 3,
        "answerable_questions": 2,
        "unanswerable_questions": 1,

        "retrieval_metrics": {
            "evaluated_questions": 2,
            "hit_rate_at_k": 1.0,
            "precision_at_k": 0.5,
            "recall_at_k": 1.0,
            "mrr_at_k": 0.75,
        },

        "abstention_metrics": {
            "correct_abstentions": 1,
            "incorrect_abstentions": 0,
            "abstention_accuracy": 1.0,
        },

        "question_results": [
            {
                "question_id": "Q001",
                "question": "What is the refund eligibility period?",
                "answerable": True,
                "retrieved_chunk_ids": [
                    "chunk_001",
                    "chunk_002",
                    "chunk_003",
                ],
                "status": "success",
                "retrieval_metrics": {
                    "hit_rate_at_k": 1.0,
                    "precision_at_k": 0.6667,
                    "recall_at_k": 1.0,
                    "reciprocal_rank": 1.0,
                },
            },
            {
                "question_id": "Q002",
                "question": "How long does refund processing take?",
                "answerable": True,
                "retrieved_chunk_ids": [
                    "chunk_010",
                    "chunk_020",
                    "chunk_030",
                ],
                "status": "success",
                "retrieval_metrics": {
                    "hit_rate_at_k": 1.0,
                    "precision_at_k": 0.3333,
                    "recall_at_k": 1.0,
                    "reciprocal_rank": 0.5,
                },
            },
            {
                "question_id": "Q003",
                "question": "What is the employee pension policy?",
                "answerable": False,
                "retrieved_chunk_ids": ["chunk_040"],
                "status": "not_found",
                "correct_abstention": True,
            },
        ],
    }


def main():

    print("=" * 60)
    print("EVALUATION REPORT GENERATOR TEST")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as temp_dir:

        print("\nSTEP 1: INITIALIZE REPORT GENERATOR")

        generator = EvaluationReportGenerator(
            output_dir=str(Path(temp_dir) / "reports")
        )

        print("Report generator initialized.")

        print("\nSTEP 2: CREATE SAMPLE EVALUATION RESULTS")

        results = create_sample_results()

        print(
            f"Total questions: {results['total_questions']}"
        )

        print("\nSTEP 3: GENERATE JSON AND CSV REPORTS")

        report_paths = generator.generate_reports(results)

        print("Reports generated successfully.")

        print("\nSTEP 4: VERIFY JSON REPORT")

        json_path = Path(report_paths["json_report"])

        assert json_path.exists()

        with json_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            json_report = json.load(file)

        assert json_report["evaluation_summary"][
            "total_questions"
        ] == 3

        assert json_report["retrieval_metrics"][
            "hit_rate_at_k"
        ] == 1.0

        assert len(
            json_report["question_results"]
        ) == 3

        print("JSON report validated successfully.")

        print("\nSTEP 5: VERIFY CSV REPORT")

        csv_path = Path(report_paths["csv_report"])

        assert csv_path.exists()

        with csv_path.open(
            "r",
            encoding="utf-8",
            newline=""
        ) as file:

            rows = list(csv.DictReader(file))

        assert len(rows) == 3

        assert rows[0]["question_id"] == "Q001"
        assert rows[1]["question_id"] == "Q002"
        assert rows[2]["question_id"] == "Q003"

        assert rows[2]["status"] == "not_found"

        print("CSV report validated successfully.")

        print("\nSTEP 6: DISPLAY GENERATED FILES")

        print(f"JSON: {json_path.name}")
        print(f"CSV:  {csv_path.name}")

        print("\nSTEP 7: TEST INVALID INPUT")

        try:
            generator.generate_reports({})

            raise AssertionError(
                "Invalid input was not rejected."
            )

        except EvaluationReportError:
            print("Invalid input correctly rejected.")

    print("\n" + "=" * 60)
    print("ALL EVALUATION REPORT TESTS PASSED.")
    print("=" * 60)


if __name__ == "__main__":
    main()
