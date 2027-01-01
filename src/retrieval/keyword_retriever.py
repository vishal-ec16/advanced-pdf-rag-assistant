
"""
BM25 Keyword Retriever

Responsibilities:
1. Tokenize document chunks.
2. Build a BM25 keyword index.
3. Tokenize incoming user queries.
4. Calculate BM25 relevance scores.
5. Support metadata filtering.
6. Remove zero or insufficient BM25 scores.
7. Return ranked document chunks.
8. Preserve original chunk metadata.
9. Validate inputs and handle errors.
"""

import re
from typing import Any

from rank_bm25 import BM25Okapi

from src.retrieval.metadata_filter import (
    MetadataFilter,
    MetadataFilterError,
)


class KeywordRetrieverError(Exception):
    """Raised when keyword retrieval fails."""


class BM25KeywordRetriever:
    """Retrieve relevant document chunks using BM25."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
    ) -> None:

        # -------------------------------------------------
        # STEP 1: VALIDATE INPUT CHUNKS
        # -------------------------------------------------

        if not isinstance(chunks, list) or not chunks:
            raise KeywordRetrieverError(
                "Chunks must be a non-empty list."
            )

        self.chunks = chunks

        self.metadata_filter = MetadataFilter()

        self.tokenized_corpus: list[list[str]] = []

        # -------------------------------------------------
        # STEP 2: TOKENIZE DOCUMENT CHUNKS
        # -------------------------------------------------

        for chunk in self.chunks:

            if not isinstance(chunk, dict):
                raise KeywordRetrieverError(
                    "Every chunk must be a dictionary."
                )

            chunk_text = chunk.get("chunk_text")

            if (
                not isinstance(chunk_text, str)
                or not chunk_text.strip()
            ):
                raise KeywordRetrieverError(
                    "Every chunk must contain non-empty "
                    "'chunk_text'."
                )

            tokens = self._tokenize(chunk_text)

            if not tokens:
                raise KeywordRetrieverError(
                    "Chunk contains no searchable tokens."
                )

            self.tokenized_corpus.append(tokens)

        # -------------------------------------------------
        # STEP 3: BUILD BM25 INDEX
        # -------------------------------------------------

        try:

            self.bm25 = BM25Okapi(
                self.tokenized_corpus
            )

        except Exception as error:

            raise KeywordRetrieverError(
                f"BM25 index initialization failed: {error}"
            ) from error

        print(
            "BM25 keyword retriever initialized successfully."
        )

        print(
            f"Indexed document chunks: {len(self.chunks)}"
        )

    # -----------------------------------------------------
    # TEXT TOKENIZATION
    # -----------------------------------------------------

    @staticmethod
    def _tokenize(
        text: str,
    ) -> list[str]:
        """
        Convert text into lowercase word tokens.

        Example:
            "Track My Order!"

        Output:
            ["track", "my", "order"]
        """

        if not isinstance(text, str):
            raise KeywordRetrieverError(
                "Text must be a string."
            )

        tokens = re.findall(
            r"\b\w+\b",
            text.lower(),
        )

        return tokens

    # -----------------------------------------------------
    # BM25 SEARCH
    # -----------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 3,
        metadata_filters: dict[str, Any] | None = None,
        min_bm25_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """
        Retrieve document chunks using BM25.

        Parameters:
            query:
                User search query.

            top_k:
                Maximum number of results.

            metadata_filters:
                Optional metadata constraints.

            min_bm25_score:
                Minimum BM25 score required.
                Scores must be strictly greater than
                this value to be returned.

        Returns:
            Ranked document chunks with BM25 scores.
        """

        # -------------------------------------------------
        # STEP 1: VALIDATE QUERY
        # -------------------------------------------------

        if not isinstance(query, str) or not query.strip():
            raise KeywordRetrieverError(
                "Query must be a non-empty string."
            )

        # -------------------------------------------------
        # STEP 2: VALIDATE TOP K
        # -------------------------------------------------

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise KeywordRetrieverError(
                "top_k must be a positive integer."
            )

        # -------------------------------------------------
        # STEP 3: VALIDATE BM25 THRESHOLD
        # -------------------------------------------------

        if (
            isinstance(min_bm25_score, bool)
            or not isinstance(
                min_bm25_score,
                (int, float),
            )
            or min_bm25_score < 0
        ):
            raise KeywordRetrieverError(
                "min_bm25_score must be a "
                "non-negative number."
            )

        # -------------------------------------------------
        # STEP 4: TOKENIZE QUERY
        # -------------------------------------------------

        query_tokens = self._tokenize(
            query
        )

        if not query_tokens:
            raise KeywordRetrieverError(
                "Query does not contain searchable tokens."
            )

        try:

            # -------------------------------------------------
            # STEP 5: APPLY METADATA FILTERS
            # -------------------------------------------------

            eligible_chunks = (
                self.metadata_filter.filter_chunks(
                    chunks=self.chunks,
                    filters=metadata_filters,
                )
            )

            if not eligible_chunks:
                return []

            eligible_chunk_ids = {
                chunk["chunk_id"]
                for chunk in eligible_chunks
            }

            # -------------------------------------------------
            # STEP 6: CALCULATE BM25 SCORES
            # -------------------------------------------------

            all_scores = self.bm25.get_scores(
                query_tokens
            )

            # -------------------------------------------------
            # STEP 7: FILTER AND COLLECT RESULTS
            # -------------------------------------------------

            scored_results = []

            for index, chunk in enumerate(self.chunks):

                if chunk["chunk_id"] not in eligible_chunk_ids:
                    continue

                score = float(
                    all_scores[index]
                )

                # Exclude zero or insufficient scores.
                if score <= min_bm25_score:
                    continue

                result = {
                    **chunk,
                    "bm25_score": score,
                }

                scored_results.append(result)

            # -------------------------------------------------
            # STEP 8: SORT BY BM25 SCORE
            # -------------------------------------------------

            scored_results.sort(
                key=lambda item: item["bm25_score"],
                reverse=True,
            )

            # -------------------------------------------------
            # STEP 9: SELECT TOP K
            # -------------------------------------------------

            selected_results = scored_results[:top_k]

            # -------------------------------------------------
            # STEP 10: ASSIGN RANKS
            # -------------------------------------------------

            for rank, result in enumerate(
                selected_results,
                start=1,
            ):

                result["rank"] = rank

            return selected_results

        except MetadataFilterError as error:

            raise KeywordRetrieverError(
                f"Metadata filtering failed: {error}"
            ) from error

        except KeywordRetrieverError:
            raise

        except Exception as error:

            raise KeywordRetrieverError(
                f"BM25 retrieval failed: {error}"
            ) from error

    # -----------------------------------------------------
    # BM25 INDEX INFORMATION
    # -----------------------------------------------------

    def get_index_info(self) -> dict[str, Any]:
        """Return BM25 index statistics."""

        total_tokens = sum(
            len(tokens)
            for tokens in self.tokenized_corpus
        )

        return {
            "retriever_type": "BM25",
            "total_chunks": len(self.chunks),
            "total_tokens": total_tokens,
            "average_tokens_per_chunk": round(
                total_tokens / len(self.chunks),
                2,
            ),
            "tokenization": "lowercase_regex",
            "score_threshold": "configurable",
        }
