
"""
Retrieval metrics for the Advanced PDF RAG Assistant.

Responsibilities:
1. Calculate Hit Rate@K.
2. Calculate Precision@K.
3. Calculate Recall@K.
4. Calculate Reciprocal Rank and MRR@K.
5. Aggregate retrieval metrics across multiple questions.

Only answerable questions with known expected chunk IDs
should be included in retrieval metric calculations.
"""

from typing import Any


class RetrievalMetricsError(Exception):
    """Raised when retrieval metric calculation fails."""


def _validate_chunk_ids(
    chunk_ids: list[str],
    field_name: str,
) -> None:
    """Validate a list of chunk IDs."""

    if not isinstance(chunk_ids, list):
        raise RetrievalMetricsError(
            f"{field_name} must be a list."
        )

    for chunk_id in chunk_ids:

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise RetrievalMetricsError(
                f"{field_name} must contain non-empty strings."
            )


def _remove_duplicates(
    chunk_ids: list[str],
) -> list[str]:
    """Remove duplicate IDs while preserving their order."""

    return list(dict.fromkeys(chunk_ids))


def calculate_retrieval_metrics(
    retrieved_chunk_ids: list[str],
    expected_chunk_ids: list[str],
    k: int = 3,
) -> dict[str, Any]:
    """
    Calculate retrieval metrics for one question.

    Args:
        retrieved_chunk_ids:
            Chunk IDs returned by the retrieval system,
            ordered by retrieval relevance.

        expected_chunk_ids:
            Ground-truth relevant chunk IDs.

        k:
            Number of top retrieved chunks to evaluate.

    Returns:
        Dictionary containing retrieval metrics.
    """

    _validate_chunk_ids(
        retrieved_chunk_ids,
        "retrieved_chunk_ids",
    )

    _validate_chunk_ids(
        expected_chunk_ids,
        "expected_chunk_ids",
    )

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise RetrievalMetricsError(
            "k must be a positive integer."
        )

    if not expected_chunk_ids:
        raise RetrievalMetricsError(
            "Expected chunk IDs cannot be empty. "
            "Unanswerable questions must be excluded "
            "from retrieval metrics."
        )

    # Remove duplicates to avoid counting the same chunk twice.
    retrieved_chunk_ids = _remove_duplicates(
        retrieved_chunk_ids
    )

    expected_chunk_ids = _remove_duplicates(
        expected_chunk_ids
    )

    # Consider only the first K retrieved chunks.
    top_k_chunk_ids = retrieved_chunk_ids[:k]

    expected_set = set(expected_chunk_ids)

    relevant_retrieved = [
        chunk_id
        for chunk_id in top_k_chunk_ids
        if chunk_id in expected_set
    ]

    relevant_count = len(relevant_retrieved)

    # -----------------------------------------------------
    # HIT RATE @ K
    # -----------------------------------------------------

    hit_rate_at_k = (
        1.0 if relevant_count > 0 else 0.0
    )

    # -----------------------------------------------------
    # PRECISION @ K
    # -----------------------------------------------------

    # The denominator is always K.
    # Missing result positions count as non-relevant.
    precision_at_k = relevant_count / k

    # -----------------------------------------------------
    # RECALL @ K
    # -----------------------------------------------------

    recall_at_k = (
        relevant_count / len(expected_chunk_ids)
    )

    # -----------------------------------------------------
    # RECIPROCAL RANK
    # -----------------------------------------------------

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(
        top_k_chunk_ids,
        start=1,
    ):

        if chunk_id in expected_set:

            reciprocal_rank = 1.0 / rank
            break

    return {
        "retrieved_count": len(retrieved_chunk_ids),
        "evaluated_at_k": k,
        "expected_relevant_count": len(expected_chunk_ids),
        "relevant_retrieved_count": relevant_count,
        "hit_rate_at_k": hit_rate_at_k,
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "reciprocal_rank": reciprocal_rank,
        "mrr_at_k": reciprocal_rank,
    }


def calculate_aggregate_metrics(
    question_metrics: list[dict[str, Any]],
) -> dict[str, float]:
    """
    Calculate average retrieval metrics across questions.

    Args:
        question_metrics:
            List of dictionaries returned by
            calculate_retrieval_metrics().

    Returns:
        Average retrieval metrics across all questions.
    """

    if not isinstance(question_metrics, list):
        raise RetrievalMetricsError(
            "question_metrics must be a list."
        )

    if not question_metrics:
        raise RetrievalMetricsError(
            "Cannot aggregate an empty metrics list."
        )

    required_fields = {
        "hit_rate_at_k",
        "precision_at_k",
        "recall_at_k",
        "mrr_at_k",
    }

    for index, metrics in enumerate(question_metrics):

        if not isinstance(metrics, dict):
            raise RetrievalMetricsError(
                f"Metrics record at index {index} must be a dictionary."
            )

        missing_fields = required_fields - set(metrics.keys())

        if missing_fields:
            raise RetrievalMetricsError(
                f"Metrics record at index {index} is missing: "
                f"{sorted(missing_fields)}"
            )

    total_questions = len(question_metrics)

    return {
        "evaluated_questions": total_questions,

        "hit_rate_at_k": sum(
            item["hit_rate_at_k"]
            for item in question_metrics
        ) / total_questions,

        "precision_at_k": sum(
            item["precision_at_k"]
            for item in question_metrics
        ) / total_questions,

        "recall_at_k": sum(
            item["recall_at_k"]
            for item in question_metrics
        ) / total_questions,

        "mrr_at_k": sum(
            item["mrr_at_k"]
            for item in question_metrics
        ) / total_questions,
    }
