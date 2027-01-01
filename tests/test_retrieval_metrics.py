
"""
Test retrieval metrics using known ground-truth examples.
"""

from src.evaluation.retrieval_metrics import (
    calculate_retrieval_metrics,
    calculate_aggregate_metrics,
    RetrievalMetricsError,
)


def main():

    print("=" * 60)
    print("RETRIEVAL METRICS TEST")
    print("=" * 60)

    # -----------------------------------------------------
    # TEST CASE 1: PERFECT RETRIEVAL
    # -----------------------------------------------------

    print("\nTEST 1: PERFECT RETRIEVAL")

    metrics_1 = calculate_retrieval_metrics(
        retrieved_chunk_ids=[
            "chunk_001",
            "chunk_002",
            "chunk_003",
        ],
        expected_chunk_ids=[
            "chunk_001",
            "chunk_002",
        ],
        k=3,
    )

    print(metrics_1)

    assert metrics_1["hit_rate_at_k"] == 1.0
    assert abs(metrics_1["precision_at_k"] - 2 / 3) < 1e-9
    assert metrics_1["recall_at_k"] == 1.0
    assert metrics_1["mrr_at_k"] == 1.0

    # -----------------------------------------------------
    # TEST CASE 2: RELEVANT RESULT AT RANK 2
    # -----------------------------------------------------

    print("\nTEST 2: RELEVANT RESULT AT RANK 2")

    metrics_2 = calculate_retrieval_metrics(
        retrieved_chunk_ids=[
            "chunk_010",
            "chunk_020",
            "chunk_030",
        ],
        expected_chunk_ids=[
            "chunk_020",
        ],
        k=3,
    )

    print(metrics_2)

    assert metrics_2["hit_rate_at_k"] == 1.0
    assert abs(metrics_2["precision_at_k"] - 1 / 3) < 1e-9
    assert metrics_2["recall_at_k"] == 1.0
    assert metrics_2["mrr_at_k"] == 0.5

    # -----------------------------------------------------
    # TEST CASE 3: NO RELEVANT RESULT
    # -----------------------------------------------------

    print("\nTEST 3: NO RELEVANT RESULT")

    metrics_3 = calculate_retrieval_metrics(
        retrieved_chunk_ids=[
            "chunk_010",
            "chunk_020",
            "chunk_030",
        ],
        expected_chunk_ids=[
            "chunk_999",
        ],
        k=3,
    )

    print(metrics_3)

    assert metrics_3["hit_rate_at_k"] == 0.0
    assert metrics_3["precision_at_k"] == 0.0
    assert metrics_3["recall_at_k"] == 0.0
    assert metrics_3["mrr_at_k"] == 0.0

    # -----------------------------------------------------
    # TEST CASE 4: AGGREGATE METRICS
    # -----------------------------------------------------

    print("\nTEST 4: AGGREGATE METRICS")

    aggregate = calculate_aggregate_metrics(
        [
            metrics_1,
            metrics_2,
            metrics_3,
        ]
    )

    print(aggregate)

    assert abs(
        aggregate["hit_rate_at_k"] - 2 / 3
    ) < 1e-9

    assert abs(
        aggregate["precision_at_k"] - 1 / 3
    ) < 1e-9

    assert abs(
        aggregate["recall_at_k"] - 2 / 3
    ) < 1e-9

    assert abs(
        aggregate["mrr_at_k"] - 0.5
    ) < 1e-9

    # -----------------------------------------------------
    # TEST CASE 5: INVALID INPUT
    # -----------------------------------------------------

    print("\nTEST 5: INVALID INPUT")

    try:

        calculate_retrieval_metrics(
            retrieved_chunk_ids=["chunk_001"],
            expected_chunk_ids=[],
            k=3,
        )

        raise AssertionError(
            "Expected RetrievalMetricsError was not raised."
        )

    except RetrievalMetricsError:

        print(
            "Empty expected chunk IDs correctly rejected."
        )

    print("\n" + "=" * 60)
    print("ALL RETRIEVAL METRICS TESTS PASSED.")
    print("=" * 60)


if __name__ == "__main__":
    main()
