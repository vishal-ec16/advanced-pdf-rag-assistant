
"""
Evaluation dataset loader for the Advanced PDF RAG Assistant.

Responsibilities:
1. Load the RAG evaluation dataset from a JSON file.
2. Validate the dataset structure.
3. Validate individual question records.
4. Check that question IDs are unique.
5. Validate answerable and unanswerable question records.
6. Return a clean list of evaluation questions.
"""

import json
from pathlib import Path
from typing import Any


class DatasetLoaderError(Exception):
    """Raised when the evaluation dataset cannot be loaded or validated."""


class RAGDatasetLoader:

    REQUIRED_FIELDS = {
        "id",
        "question",
        "expected_answer",
        "expected_source_pages",
        "expected_chunk_ids",
        "answerable",
        "category",
    }

    def load_dataset(self, file_path: str | Path) -> list[dict[str, Any]]:
        """
        Load and validate the evaluation dataset.

        Args:
            file_path: Path to the JSON evaluation dataset.

        Returns:
            List of validated evaluation question records.
        """

        path = Path(file_path)

        if not path.exists():
            raise DatasetLoaderError(
                f"Evaluation dataset not found: {path}"
            )

        if not path.is_file():
            raise DatasetLoaderError(
                f"Provided dataset path is not a file: {path}"
            )

        if path.suffix.lower() != ".json":
            raise DatasetLoaderError(
                "Evaluation dataset must be a JSON file."
            )

        try:
            with path.open("r", encoding="utf-8") as file:
                dataset = json.load(file)

        except json.JSONDecodeError as error:
            raise DatasetLoaderError(
                f"Invalid JSON format: {error}"
            ) from error

        except OSError as error:
            raise DatasetLoaderError(
                f"Unable to read dataset: {error}"
            ) from error

        # Support either a JSON list or an object containing a questions list.
        
        # Extract evaluation questions from the JSON structure.
        if isinstance(dataset, dict):

            if "test_cases" in dataset:
                dataset = dataset["test_cases"]

            elif "questions" in dataset:
                dataset = dataset["questions"]

            else:
                raise DatasetLoaderError(
                    "Dataset must contain either a "
                    "'test_cases' or 'questions' list."
                )

        if not isinstance(dataset, list):
            raise DatasetLoaderError(
                "Evaluation questions must be stored in a JSON list."
            )


        if not dataset:
            raise DatasetLoaderError(
                "Evaluation dataset is empty."
            )

        self.validate_dataset(dataset)

        return dataset

    def validate_dataset(
        self,
        dataset: list[dict[str, Any]]
    ) -> None:
        """Validate the complete evaluation dataset."""

        seen_ids = set()

        for index, record in enumerate(dataset):

            if not isinstance(record, dict):
                raise DatasetLoaderError(
                    f"Question at index {index} must be a JSON object."
                )

            missing_fields = self.REQUIRED_FIELDS - set(record.keys())

            if missing_fields:
                raise DatasetLoaderError(
                    f"Question at index {index} is missing fields: "
                    f"{sorted(missing_fields)}"
                )

            question_id = record["id"]

            if not isinstance(question_id, str) or not question_id.strip():
                raise DatasetLoaderError(
                    f"Question at index {index} has an invalid ID."
                )

            if question_id in seen_ids:
                raise DatasetLoaderError(
                    f"Duplicate question ID found: {question_id}"
                )

            seen_ids.add(question_id)

            if not isinstance(record["question"], str) or not record["question"].strip():
                raise DatasetLoaderError(
                    f"{question_id}: question must be a non-empty string."
                )

            if not isinstance(record["expected_answer"], str):
                raise DatasetLoaderError(
                    f"{question_id}: expected_answer must be a string."
                )

            if not isinstance(record["expected_source_pages"], list):
                raise DatasetLoaderError(
                    f"{question_id}: expected_source_pages must be a list."
                )

            if not isinstance(record["expected_chunk_ids"], list):
                raise DatasetLoaderError(
                    f"{question_id}: expected_chunk_ids must be a list."
                )

            if not all(
                isinstance(page, int) and not isinstance(page, bool) and page > 0
                for page in record["expected_source_pages"]
            ):
                raise DatasetLoaderError(
                    f"{question_id}: source pages must be positive integers."
                )

            if not all(
                isinstance(chunk_id, str) and chunk_id.strip()
                for chunk_id in record["expected_chunk_ids"]
            ):
                raise DatasetLoaderError(
                    f"{question_id}: chunk IDs must be non-empty strings."
                )

            if not isinstance(record["answerable"], bool):
                raise DatasetLoaderError(
                    f"{question_id}: answerable must be true or false."
                )

            if not isinstance(record["category"], str) or not record["category"].strip():
                raise DatasetLoaderError(
                    f"{question_id}: category must be a non-empty string."
                )

            # Unanswerable questions must not have expected document sources.
            if not record["answerable"]:
                if record["expected_source_pages"] or record["expected_chunk_ids"]:
                    raise DatasetLoaderError(
                        f"{question_id}: unanswerable questions must have "
                        "empty expected source pages and chunk IDs."
                    )

        print("Evaluation dataset validation successful.")

    def get_dataset_summary(
        self,
        dataset: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Return basic statistics about the evaluation dataset."""

        total_questions = len(dataset)

        answerable_count = sum(
            1 for item in dataset if item["answerable"]
        )

        unanswerable_count = total_questions - answerable_count

        categories = {}

        for item in dataset:
            category = item["category"]
            categories[category] = categories.get(category, 0) + 1

        return {
            "total_questions": total_questions,
            "answerable_questions": answerable_count,
            "unanswerable_questions": unanswerable_count,
            "categories": categories,
        }
