
"""
RAG evaluator for the Advanced PDF RAG Assistant.

Responsibilities:
1. Evaluate retrieval results against ground-truth chunk IDs.
2. Calculate retrieval metrics for answerable questions.
3. Evaluate abstention behaviour for unanswerable questions.
4. Calculate answerability coverage and classification accuracy.
5. Identify false abstentions and incorrect answers.
6. Aggregate retrieval and abstention metrics.
7. Preserve per-question evaluation results for reporting.
"""

from typing import Any, Callable

from src.evaluation.retrieval_metrics import (
    calculate_retrieval_metrics,
    calculate_aggregate_metrics,
    RetrievalMetricsError,
)


class RAGEvaluatorError(Exception):
    """Raised when RAG evaluation fails."""


class RAGEvaluator:

    def __init__(self, k: int = 3):

        if (
            not isinstance(k, int)
            or isinstance(k, bool)
            or k <= 0
        ):
            raise RAGEvaluatorError(
                "k must be a positive integer."
            )

        self.k = k

    def evaluate(
        self,
        dataset: list[dict[str, Any]],
        retrieval_function: Callable,
        answer_function: Callable,
    ) -> dict[str, Any]:
        """
        Evaluate the RAG system using the supplied functions.

        retrieval_function:
            Accepts a question and returns retrieved chunk records.

        answer_function:
            Accepts a question and retrieved chunks and returns
            an answer-generation result dictionary.
        """

        if not isinstance(dataset, list) or not dataset:
            raise RAGEvaluatorError(
                "Dataset must be a non-empty list."
            )

        if not callable(retrieval_function):
            raise RAGEvaluatorError(
                "retrieval_function must be callable."
            )

        if not callable(answer_function):
            raise RAGEvaluatorError(
                "answer_function must be callable."
            )

        question_results = []
        retrieval_metrics_list = []

        answerable_count = 0
        unanswerable_count = 0

        # Answerability classification counters
        answerable_successes = 0
        false_abstentions = 0

        correct_abstentions = 0
        incorrect_answers = 0

        for question_data in dataset:

            question_id = question_data["id"]
            question = question_data["question"]
            answerable = question_data["answerable"]

            try:

                # -----------------------------------------
                # STEP 1: RETRIEVE DOCUMENT CHUNKS
                # -----------------------------------------

                retrieved_chunks = retrieval_function(
                    question
                )

                if not isinstance(retrieved_chunks, list):
                    raise RAGEvaluatorError(
                        f"{question_id}: retrieval function "
                        "must return a list."
                    )

                retrieved_chunk_ids = []

                for chunk in retrieved_chunks:

                    if not isinstance(chunk, dict):
                        raise RAGEvaluatorError(
                            f"{question_id}: every retrieved "
                            "chunk must be a dictionary."
                        )

                    if "chunk_id" not in chunk:
                        raise RAGEvaluatorError(
                            f"{question_id}: retrieved chunk "
                            "is missing 'chunk_id'."
                        )

                    retrieved_chunk_ids.append(
                        chunk["chunk_id"]
                    )

                # -----------------------------------------
                # STEP 2: GENERATE ANSWER
                # -----------------------------------------

                answer_result = answer_function(
                    question,
                    retrieved_chunks,
                )

                if not isinstance(answer_result, dict):
                    raise RAGEvaluatorError(
                        f"{question_id}: answer function "
                        "must return a dictionary."
                    )

                status = answer_result.get("status")
                answer = answer_result.get("answer", "")

                if not isinstance(status, str):
                    raise RAGEvaluatorError(
                        f"{question_id}: answer result "
                        "must contain a string status."
                    )

                # -----------------------------------------
                # STEP 3: EVALUATE ANSWERABLE QUESTIONS
                # -----------------------------------------

                if answerable:

                    answerable_count += 1

                    metrics = calculate_retrieval_metrics(
                        retrieved_chunk_ids=retrieved_chunk_ids,
                        expected_chunk_ids=(
                            question_data["expected_chunk_ids"]
                        ),
                        k=self.k,
                    )

                    retrieval_metrics_list.append(metrics)

                    # An answerable question is correctly
                    # handled only when status is success.
                    answered_successfully = (
                        status == "success"
                    )

                    if answered_successfully:
                        answerable_successes += 1
                    else:
                        false_abstentions += 1

                    question_results.append({
                        "question_id": question_id,
                        "question": question,
                        "answerable": True,
                        "retrieved_chunk_ids": retrieved_chunk_ids,
                        "retrieval_metrics": metrics,
                        "answer": answer,
                        "status": status,
                        "answered_successfully": (
                            answered_successfully
                        ),
                        "false_abstention": (
                            not answered_successfully
                        ),
                    })

                # -----------------------------------------
                # STEP 4: EVALUATE UNANSWERABLE QUESTIONS
                # -----------------------------------------

                else:

                    unanswerable_count += 1

                    # The application correctly abstains
                    # when its answer generator returns not_found.
                    abstained = status == "not_found"

                    if abstained:
                        correct_abstentions += 1
                    else:
                        incorrect_answers += 1

                    question_results.append({
                        "question_id": question_id,
                        "question": question,
                        "answerable": False,
                        "retrieved_chunk_ids": retrieved_chunk_ids,
                        "answer": answer,
                        "status": status,
                        "correct_abstention": abstained,
                        "incorrect_answer": not abstained,
                    })

            except RetrievalMetricsError as error:

                raise RAGEvaluatorError(
                    f"Metric calculation failed for "
                    f"{question_id}: {error}"
                ) from error

            except RAGEvaluatorError:
                raise

            except Exception as error:

                raise RAGEvaluatorError(
                    f"Evaluation failed for {question_id}: {error}"
                ) from error

        # ---------------------------------------------
        # STEP 5: AGGREGATE RETRIEVAL METRICS
        # ---------------------------------------------

        if retrieval_metrics_list:

            aggregate_retrieval_metrics = (
                calculate_aggregate_metrics(
                    retrieval_metrics_list
                )
            )

        else:

            aggregate_retrieval_metrics = {}

        # ---------------------------------------------
        # STEP 6: CALCULATE ANSWERABILITY METRICS
        # ---------------------------------------------

        answerable_coverage = (
            answerable_successes / answerable_count
            if answerable_count > 0
            else 0.0
        )

        abstention_accuracy = (
            correct_abstentions / unanswerable_count
            if unanswerable_count > 0
            else 0.0
        )

        correct_classifications = (
            answerable_successes
            + correct_abstentions
        )

        answerability_accuracy = (
            correct_classifications / len(dataset)
        )

        # ---------------------------------------------
        # STEP 7: RETURN COMPLETE EVALUATION RESULTS
        # ---------------------------------------------

        return {
            "total_questions": len(dataset),

            "answerable_questions": answerable_count,

            "unanswerable_questions": unanswerable_count,

            "retrieval_metrics": aggregate_retrieval_metrics,

            "answerability_metrics": {
                "answerable_successes": answerable_successes,
                "false_abstentions": false_abstentions,
                "answerable_coverage": answerable_coverage,
                "correct_classifications": correct_classifications,
                "answerability_accuracy": answerability_accuracy,
            },

            "abstention_metrics": {
                "correct_abstentions": correct_abstentions,
                "incorrect_abstentions": incorrect_answers,
                "abstention_accuracy": abstention_accuracy,
            },

            "question_results": question_results,
        }
