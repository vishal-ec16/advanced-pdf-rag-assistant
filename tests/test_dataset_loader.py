
"""
Test the RAG evaluation dataset loader.
"""

from pathlib import Path

from src.evaluation.dataset_loader import (
    RAGDatasetLoader,
    DatasetLoaderError,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "rag_test_dataset.json"
)


def main():

    print("=" * 60)
    print("RAG EVALUATION DATASET LOADER TEST")
    print("=" * 60)

    try:

        loader = RAGDatasetLoader()

        print("\nSTEP 1: LOAD EVALUATION DATASET")

        dataset = loader.load_dataset(
            DATASET_PATH
        )

        print("Dataset loaded successfully.")

        print("\nSTEP 2: DISPLAY DATASET SUMMARY")

        summary = loader.get_dataset_summary(
            dataset
        )

        for key, value in summary.items():

            print(f"{key}: {value}")

        print("\nSTEP 3: DISPLAY SAMPLE QUESTIONS")

        for question in dataset[:3]:

            print("\nQuestion ID:", question["id"])
            print("Question:", question["question"])
            print("Answerable:", question["answerable"])
            print("Category:", question["category"])
            print(
                "Expected pages:",
                question["expected_source_pages"],
            )
            print(
                "Expected chunks:",
                question["expected_chunk_ids"],
            )

        print("\nSTEP 4: VERIFY DATASET COUNTS")

        assert len(dataset) == 30

        answerable_count = sum(
            item["answerable"] for item in dataset
        )

        unanswerable_count = sum(
            not item["answerable"] for item in dataset
        )

        assert answerable_count == 26
        assert unanswerable_count == 4

        print("Total question count verified.")
        print("Answerable question count verified.")
        print("Unanswerable question count verified.")

        print("\nDATASET LOADER TEST PASSED.")

    except DatasetLoaderError as error:

        print("\nDATASET LOADER TEST FAILED:")
        print(error)

    except AssertionError:

        print("\nDATASET COUNT VALIDATION FAILED.")


if __name__ == "__main__":
    main()
