
"""
Hybrid Retriever

Responsibilities:
1. Run semantic retrieval using FAISS.
2. Run keyword retrieval using BM25.
3. Apply metadata filters.
4. Combine retrieval rankings using RRF.
5. Deduplicate chunks using chunk IDs.
6. Return a unified ranked result.
7. Preserve source metadata and individual retrieval scores.
"""

from typing import Any

from src.retrieval.vector_store import (
    FAISSVectorStore,
    VectorStoreError,
)

from src.retrieval.keyword_retriever import (
    BM25KeywordRetriever,
    KeywordRetrieverError,
)

from src.retrieval.metadata_filter import (
    MetadataFilter,
    MetadataFilterError,
)


class HybridRetrieverError(Exception):
    """Raised when hybrid retrieval fails."""


class HybridRetriever:
    """Combine FAISS semantic search and BM25 keyword search."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        keyword_retriever: BM25KeywordRetriever,
        rrf_k: int = 60,
    ) -> None:

        if not isinstance(vector_store, FAISSVectorStore):
            raise HybridRetrieverError(
                "A valid FAISSVectorStore is required."
            )

        if not isinstance(
            keyword_retriever,
            BM25KeywordRetriever,
        ):
            raise HybridRetrieverError(
                "A valid BM25KeywordRetriever is required."
            )

        if (
            isinstance(rrf_k, bool)
            or not isinstance(rrf_k, int)
            or rrf_k < 1
        ):
            raise HybridRetrieverError(
                "rrf_k must be a positive integer."
            )

        self.vector_store = vector_store
        self.keyword_retriever = keyword_retriever
        self.rrf_k = rrf_k

        self.metadata_filter = MetadataFilter()

        print("Hybrid retriever initialized successfully.")
        print(f"RRF constant: {self.rrf_k}")

    def search(
        self,
        query: str,
        query_embedding: Any,
        top_k: int = 3,
        semantic_top_k: int = 5,
        keyword_top_k: int = 5,
        min_similarity_score: float | None = None,
        min_bm25_score: float = 0.0,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Perform semantic and keyword retrieval,
        then combine rankings using RRF.
        """

        if not isinstance(query, str) or not query.strip():
            raise HybridRetrieverError(
                "Query must be a non-empty string."
            )

        for name, value in (
            ("top_k", top_k),
            ("semantic_top_k", semantic_top_k),
            ("keyword_top_k", keyword_top_k),
        ):

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise HybridRetrieverError(
                    f"{name} must be a positive integer."
                )

        try:

            # STEP 1: Semantic retrieval.
            semantic_results = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=semantic_top_k,
                min_similarity_score=min_similarity_score,
            )

            # STEP 2: Apply metadata filters to semantic results.
            semantic_results = (
                self.metadata_filter.filter_chunks(
                    chunks=semantic_results,
                    filters=metadata_filters,
                )
            )

            # STEP 3: Keyword retrieval.
            keyword_results = self.keyword_retriever.search(
                query=query,
                top_k=keyword_top_k,
                metadata_filters=metadata_filters,
                min_bm25_score=min_bm25_score,
            )

            # STEP 4: Store combined rankings.
            combined: dict[str, dict[str, Any]] = {}

            # STEP 5: Add semantic rankings.
            for rank, result in enumerate(
                semantic_results,
                start=1,
            ):

                chunk_id = result["chunk_id"]

                if chunk_id not in combined:

                    combined[chunk_id] = {
                        **result,
                        "semantic_rank": None,
                        "keyword_rank": None,
                        "rrf_score": 0.0,
                    }

                combined[chunk_id]["semantic_rank"] = rank

                combined[chunk_id]["rrf_score"] += (
                    1.0 / (self.rrf_k + rank)
                )

            # STEP 6: Add keyword rankings.
            for rank, result in enumerate(
                keyword_results,
                start=1,
            ):

                chunk_id = result["chunk_id"]

                if chunk_id not in combined:

                    combined[chunk_id] = {
                        **result,
                        "semantic_rank": None,
                        "keyword_rank": None,
                        "similarity_score": None,
                        "rrf_score": 0.0,
                    }

                else:

                    # Preserve the semantic result's metadata
                    # and add the BM25 score.
                    combined[chunk_id]["bm25_score"] = (
                        result["bm25_score"]
                    )

                combined[chunk_id]["keyword_rank"] = rank

                combined[chunk_id]["rrf_score"] += (
                    1.0 / (self.rrf_k + rank)
                )

            # STEP 7: Sort by combined RRF score.
            final_results = sorted(
                combined.values(),
                key=lambda item: item["rrf_score"],
                reverse=True,
            )

            # STEP 8: Return final top-k results.
            final_results = final_results[:top_k]

            for rank, result in enumerate(
                final_results,
                start=1,
            ):

                result["hybrid_rank"] = rank

            return final_results

        except (
            VectorStoreError,
            KeywordRetrieverError,
            MetadataFilterError,
        ) as error:

            raise HybridRetrieverError(
                f"Hybrid retrieval failed: {error}"
            ) from error

        except HybridRetrieverError:
            raise

        except Exception as error:

            raise HybridRetrieverError(
                f"Unexpected hybrid retrieval error: {error}"
            ) from error
