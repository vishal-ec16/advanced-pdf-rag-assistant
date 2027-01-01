
"""
RAG evaluation report generator.

Responsibilities:
1. Validate evaluation results.
2. Generate a timestamped JSON evaluation report.
3. Generate a CSV containing question-level results.
4. Include retrieval and answerability metrics.
5. Track false abstentions and incorrect answers.
6. Create the output directory when required.
7. Return the paths of generated report files.
"""

import csv
import json
import logging

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


class EvaluationReportError(Exception):
    """Raised when evaluation report generation fails."""


class EvaluationReportGenerator:
    """
    Generates JSON and CSV reports from RAG evaluation results.
    """

    def __init__(self, output_dir: str = "outputs/reports"):
        """
        Initialize the report generator.

        Args:
            output_dir: Directory where reports will be saved.
        """

        if not isinstance(output_dir, str) or not output_dir.strip():
            raise EvaluationReportError(
                "Output directory must be a non-empty string."
            )

        self.output_dir = Path(output_dir)

        try:
            self.output_dir.mkdir(
                parents=True,
                exist_ok=True
            )

        except OSError as exc:
            raise EvaluationReportError(
                f"Could not create output directory: {exc}"
            ) from exc

        logger.info(
            "Evaluation report generator initialized."
        )

    def _validate_results(
        self,
        evaluation_results: dict[str, Any]
    ) -> None:
        """
        Validate the evaluator output structure.
        """

        if not isinstance(evaluation_results, dict):
            raise EvaluationReportError(
                "Evaluation results must be a dictionary."
            )

        required_fields = [
            "total_questions",
            "answerable_questions",
            "unanswerable_questions",
            "retrieval_metrics",
            "abstention_metrics",
            "question_results",
        ]

        for field in required_fields:
            if field not in evaluation_results:
                raise EvaluationReportError(
                    f"Missing evaluation result field: {field}"
                )

        if not isinstance(
            evaluation_results["question_results"], list
        ):
            raise EvaluationReportError(
                "question_results must be a list."
            )

        if not isinstance(
            evaluation_results["retrieval_metrics"], dict
        ):
            raise EvaluationReportError(
                "retrieval_metrics must be a dictionary."
            )

        if not isinstance(
            evaluation_results["abstention_metrics"], dict
        ):
            raise EvaluationReportError(
                "abstention_metrics must be a dictionary."
            )

        # New answerability metrics are optional for backward compatibility.
        answerability_metrics = evaluation_results.get(
            "answerability_metrics",
            {}
        )

        if not isinstance(answerability_metrics, dict):
            raise EvaluationReportError(
                "answerability_metrics must be a dictionary."
            )

    def generate_json_report(
        self,
        evaluation_results: dict[str, Any]
    ) -> Path:
        """
        Generate a complete JSON evaluation report.
        """

        self._validate_results(evaluation_results)

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        report = {
            "report_name": "RAG Evaluation Report",

            "generated_at_utc": timestamp,

            "evaluation_summary": {
                "total_questions": evaluation_results[
                    "total_questions"
                ],

                "answerable_questions": evaluation_results[
                    "answerable_questions"
                ],

                "unanswerable_questions": evaluation_results[
                    "unanswerable_questions"
                ],
            },

            "retrieval_metrics": evaluation_results[
                "retrieval_metrics"
            ],

            "answerability_metrics": evaluation_results.get(
                "answerability_metrics",
                {}
            ),

            "abstention_metrics": evaluation_results[
                "abstention_metrics"
            ],

            "question_results": evaluation_results[
                "question_results"
            ],
        }

        output_path = (
            self.output_dir / "rag_evaluation_report.json"
        )

        try:
            with output_path.open(
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    report,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

        except (OSError, TypeError, ValueError) as exc:
            raise EvaluationReportError(
                f"Could not generate JSON report: {exc}"
            ) from exc

        logger.info(
            "JSON evaluation report generated: %s",
            output_path
        )

        return output_path

    def generate_csv_report(
        self,
        evaluation_results: dict[str, Any]
    ) -> Path:
        """
        Generate a CSV report with one row per question.

        Each row contains:
        - Question information
        - Retrieved chunks
        - Retrieval metrics
        - Answerability classification
        - False abstention information
        - Incorrect answer information
        """

        self._validate_results(evaluation_results)

        output_path = (
            self.output_dir / "rag_question_results.csv"
        )

        fieldnames = [
            "question_id",
            "question",
            "answerable",
            "retrieved_chunk_ids",
            "status",

            # Retrieval metrics
            "hit_rate_at_k",
            "precision_at_k",
            "recall_at_k",
            "reciprocal_rank",

            # Answerability metrics
            "answered_successfully",
            "false_abstention",

            # Abstention metrics
            "correct_abstention",
            "incorrect_answer",
        ]

        try:
            with output_path.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=fieldnames
                )

                writer.writeheader()

                for result in evaluation_results[
                    "question_results"
                ]:

                    retrieval_metrics = (
                        result.get("retrieval_metrics") or {}
                    )

                    row = {
                        "question_id": result.get(
                            "question_id"
                        ),

                        "question": result.get(
                            "question"
                        ),

                        "answerable": result.get(
                            "answerable"
                        ),

                        "retrieved_chunk_ids": json.dumps(
                            result.get(
                                "retrieved_chunk_ids",
                                []
                            )
                        ),

                        "status": result.get(
                            "status"
                        ),

                        # Retrieval metrics
                        "hit_rate_at_k": retrieval_metrics.get(
                            "hit_rate_at_k"
                        ),

                        "precision_at_k": retrieval_metrics.get(
                            "precision_at_k"
                        ),

                        "recall_at_k": retrieval_metrics.get(
                            "recall_at_k"
                        ),

                        "reciprocal_rank": retrieval_metrics.get(
                            "reciprocal_rank"
                        ),

                        # Answerability metrics
                        "answered_successfully": result.get(
                            "answered_successfully"
                        ),

                        "false_abstention": result.get(
                            "false_abstention"
                        ),

                        # Abstention metrics
                        "correct_abstention": result.get(
                            "correct_abstention"
                        ),

                        "incorrect_answer": result.get(
                            "incorrect_answer"
                        ),
                    }

                    writer.writerow(row)

        except (OSError, TypeError, ValueError) as exc:
            raise EvaluationReportError(
                f"Could not generate CSV report: {exc}"
            ) from exc

        logger.info(
            "CSV evaluation report generated: %s",
            output_path
        )

        return output_path

    def generate_reports(
        self,
        evaluation_results: dict[str, Any]
    ) -> dict[str, str]:
        """
        Generate both JSON and CSV reports.
        """

        self._validate_results(evaluation_results)

        json_path = self.generate_json_report(
            evaluation_results
        )

        csv_path = self.generate_csv_report(
            evaluation_results
        )

        logger.info(
            "All evaluation reports generated successfully."
        )

        return {
            "json_report": str(json_path),
            "csv_report": str(csv_path),
        }
