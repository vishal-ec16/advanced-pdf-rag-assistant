
"""
Test the RAG evaluator using mock retrieval and generation functions.

The tests verify:
1. Evaluation of answerable questions.
2. Evaluation of unanswerable questions.
3. Retrieval metric aggregation.
4. Correct abstention measurement.
5. Invalid input handling.
"""

from src.evaluation.rag_evaluator import (
    RAGEvaluator,
    RAGEvaluatorError,
)


def mock_retrieval_function(question):
    """
    Simulate retrieval results without loading FAISS or BM25.
    """

    retrieval_database = {

        "What is the refund eligibility period?": [
            {
                "chunk_id": "chunk_001",
                "chunk_text": "Refunds are available within 30 days.",
            },
            {
                "chunk_id": "chunk_002",
                "chunk_text": "Products must be in original condition.",
            },
            {
                "chunk_id": "chunk_003",
                "chunk_text": "Refund requests require inspection.",
            },
        ],

        "How long does refund processing take?": [
            {
                "chunk_id": "chunk_010",
                "chunk_text": "Refund processing information.",
            },
            {
                "chunk_id": "chunk_020",
                "chunk_text": "Refunds take 5-10 business days.",
            },
            {
                "chunk_id": "chunk_030",
                "chunk_text": "Other shipping information.",
            },
        ],

        "What is the employee pension policy?": [
            {
                "chunk_id": "chunk_040",
                "chunk_text": "Shipping and tracking information.",
            }
        ],
    }

    return retrieval_database.get(question, [])


def mock_answer_function(question, retrieved_chunks):
    """
    Simulate grounded answer generation and abstention.
    """

    if question == "What is the employee pension policy?":

        return {
            "answer": (
                "The employee pension policy is not available "
                "in the provided document."
            ),
            "status": "not_found",
        }

    return {
        "answer": "A simulated answer based on retrieved context.",
        "status": "success",
    }


def main():

    print("=" * 60)
    print("RAG EVALUATOR TEST")
    print("=" * 60)

    # -----------------------------------------------------
    # STEP 1: CREATE MOCK EVALUATION DATASET
    # -----------------------------------------------------

    print("\nSTEP 1: CREATE EVALUATION DATASET")

    dataset = [

        {
            "id": "Q001",
            "question": (
                "What is the refund eligibility period?"
            ),
            "expected_answer": "30 days",
            "expected_source_pages": [3],
            "expected_chunk_ids": [
                "chunk_001",
                "chunk_002",
            ],
            "answerable": True,
            "category": "refund_policy",
        },

        {
            "id": "Q002",
            "question": (
                "How long does refund processing take?"
            ),
            "expected_answer": "5-10 business days",
            "expected_source_pages": [3],
            "expected_chunk_ids": [
                "chunk_020",
            ],
            "answerable": True,
            "category": "refund_processing",
        },

        {
            "id": "Q003",
            "question": (
                "What is the employee pension policy?"
            ),
            "expected_answer": "",
            "expected_source_pages": [],
            "expected_chunk_ids": [],
            "answerable": False,
            "category": "unanswerable",
        },
    ]

    print(f"Total test questions: {len(dataset)}")

    # -----------------------------------------------------
    # STEP 2: INITIALIZE RAG EVALUATOR
    # -----------------------------------------------------

    print("\nSTEP 2: INITIALIZE RAG EVALUATOR")

    evaluator = RAGEvaluator(k=3)

    print("RAG evaluator initialized.")

    # -----------------------------------------------------
    # STEP 3: RUN EVALUATION
    # -----------------------------------------------------

    print("\nSTEP 3: RUN EVALUATION")

    results = evaluator.evaluate(
        dataset=dataset,
        retrieval_function=mock_retrieval_function,
        answer_function=mock_answer_function,
    )

    print("Evaluation completed successfully.")

    # -----------------------------------------------------
    # STEP 4: DISPLAY RETRIEVAL METRICS
    # -----------------------------------------------------

    print("\nSTEP 4: RETRIEVAL METRICS")

    for key, value in results["retrieval_metrics"].items():

        print(f"{key}: {value}")

    # -----------------------------------------------------
    # STEP 5: DISPLAY ABSTENTION METRICS
    # -----------------------------------------------------

    print("\nSTEP 5: ABSTENTION METRICS")

    for key, value in results["abstention_metrics"].items():

        print(f"{key}: {value}")

    # -----------------------------------------------------
    # STEP 6: DISPLAY QUESTION-LEVEL RESULTS
    # -----------------------------------------------------

    print("\nSTEP 6: QUESTION-LEVEL RESULTS")

    for question_result in results["question_results"]:

        print("\nQuestion ID:", question_result["question_id"])

        print("Question:", question_result["question"])

        print("Answerable:", question_result["answerable"])

        print(
            "Retrieved chunks:",
            question_result["retrieved_chunk_ids"],
        )

        print("Status:", question_result["status"])

        if question_result["answerable"]:

            print(
                "Retrieval metrics:",
                question_result["retrieval_metrics"],
            )

        else:

            print(
                "Correct abstention:",
                question_result["correct_abstention"],
            )

    # -----------------------------------------------------
    # STEP 7: VERIFY EXPECTED RESULTS
    # -----------------------------------------------------

    print("\nSTEP 7: VERIFY RESULTS")

    assert results["total_questions"] == 3

    assert results["answerable_questions"] == 2

    assert results["unanswerable_questions"] == 1

    retrieval_metrics = results["retrieval_metrics"]

    assert retrieval_metrics["evaluated_questions"] == 2

    assert retrieval_metrics["hit_rate_at_k"] == 1.0

    assert abs(
        retrieval_metrics["precision_at_k"] - 0.5
    ) < 1e-9

    assert retrieval_metrics["recall_at_k"] == 1.0

    # Q001 first relevant result is rank 1.
    # Q002 first relevant result is rank 2.
    # Average MRR = (1 + 0.5) / 2 = 0.75.

    assert retrieval_metrics["mrr_at_k"] == 0.75

    abstention_metrics = results["abstention_metrics"]

    assert abstention_metrics["correct_abstentions"] == 1

    assert abstention_metrics["incorrect_abstentions"] == 0

    assert abstention_metrics["abstention_accuracy"] == 1.0

    print("All evaluation assertions passed.")

    # -----------------------------------------------------
    # STEP 8: TEST INVALID INPUT
    # -----------------------------------------------------

    print("\nSTEP 8: TEST INVALID INPUT")

    try:

        evaluator.evaluate(
            dataset=[],
            retrieval_function=mock_retrieval_function,
            answer_function=mock_answer_function,
        )

        raise AssertionError(
            "Expected RAGEvaluatorError was not raised."
        )

    except RAGEvaluatorError:

        print("Empty dataset correctly rejected.")

    print("\n" + "=" * 60)
    print("ALL RAG EVALUATOR TESTS PASSED.")
    print("=" * 60)


if __name__ == "__main__":
    main()
