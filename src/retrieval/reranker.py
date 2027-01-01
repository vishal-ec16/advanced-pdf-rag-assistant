
"""
Cross-Encoder Reranker

Responsibilities:
1. Initialize a pretrained Cross-Encoder model.
2. Validate the original user query.
3. Validate retrieved candidate chunks.
4. Create query-document text pairs.
5. Calculate relevance scores using the Cross-Encoder.
6. Sort chunks by relevance score.
7. Preserve existing retrieval metadata.
8. Return reranked candidate chunks.
9. Handle model and prediction errors.
"""

from typing import Any

import numpy as np

from sentence_transformers import CrossEncoder


class RerankerError(Exception):
    """Raised when Cross-Encoder reranking fails."""


class CrossEncoderReranker:
    """Rerank retrieved document chunks using a Cross-Encoder."""

    def __init__(
        self,
        model_name: str = (
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),
        batch_size: int = 16,
    ) -> None:

        # -------------------------------------------------
        # STEP 1: VALIDATE CONFIGURATION
        # -------------------------------------------------

        if (
            not isinstance(model_name, str)
            or not model_name.strip()
        ):
            raise RerankerError(
                "Model name must be a non-empty string."
            )

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise RerankerError(
                "Batch size must be a positive integer."
            )

        self.model_name = model_name.strip()
        self.batch_size = batch_size

        # -------------------------------------------------
        # STEP 2: INITIALIZE CROSS-ENCODER MODEL
        # -------------------------------------------------

        try:

            print(
                f"Loading Cross-Encoder model: "
                f"{self.model_name}"
            )

            self.model = CrossEncoder(
                self.model_name
            )

            print(
                "Cross-Encoder model loaded successfully."
            )

        except Exception as error:

            raise RerankerError(
                f"Failed to load Cross-Encoder model: {error}"
            ) from error

        # -------------------------------------------------
        # STEP 3: INITIALIZATION INFORMATION
        # -------------------------------------------------

        print(
            "Cross-Encoder reranker initialized successfully."
        )

    # -----------------------------------------------------
    # STEP 4: VALIDATE RETRIEVED CHUNKS
    # -----------------------------------------------------

    def _validate_chunks(
        self,
        chunks: list[dict[str, Any]],
    ) -> None:

        if not isinstance(chunks, list):
            raise RerankerError(
                "Chunks must be provided as a list."
            )

        for index, chunk in enumerate(chunks):

            if not isinstance(chunk, dict):
                raise RerankerError(
                    f"Chunk at index {index} must be a dictionary."
                )

            required_fields = [
                "chunk_id",
                "chunk_text",
                "source_file",
                "page_number",
            ]

            for field in required_fields:

                if field not in chunk:
                    raise RerankerError(
                        f"Chunk at index {index} "
                        f"is missing field: {field}"
                    )

            if (
                not isinstance(chunk["chunk_id"], str)
                or not chunk["chunk_id"].strip()
            ):
                raise RerankerError(
                    f"Chunk at index {index} "
                    "has an invalid chunk_id."
                )

            if (
                not isinstance(chunk["chunk_text"], str)
                or not chunk["chunk_text"].strip()
            ):
                raise RerankerError(
                    f"Chunk at index {index} "
                    "contains empty text."
                )

            if (
                not isinstance(chunk["source_file"], str)
                or not chunk["source_file"].strip()
            ):
                raise RerankerError(
                    f"Chunk at index {index} "
                    "has an invalid source_file."
                )

            page_number = chunk["page_number"]

            if (
                isinstance(page_number, bool)
                or not isinstance(page_number, int)
                or page_number <= 0
            ):
                raise RerankerError(
                    f"Chunk at index {index} "
                    "has an invalid page_number."
                )

    # -----------------------------------------------------
    # STEP 5: RERANK CANDIDATE CHUNKS
    # -----------------------------------------------------

    def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Rerank candidate chunks using query-document relevance.

        Returns chunks sorted by Cross-Encoder score.

        Each returned chunk preserves its original retrieval
        metadata and receives:

            rerank_score
            rerank_rank
        """

        # -------------------------------------------------
        # STEP 5A: VALIDATE QUERY
        # -------------------------------------------------

        if (
            not isinstance(query, str)
            or not query.strip()
        ):
            raise RerankerError(
                "Query must be a non-empty string."
            )

        original_query = query.strip()

        # -------------------------------------------------
        # STEP 5B: VALIDATE TOP K
        # -------------------------------------------------

        if top_k is not None:

            if (
                isinstance(top_k, bool)
                or not isinstance(top_k, int)
                or top_k <= 0
            ):
                raise RerankerError(
                    "top_k must be a positive integer or None."
                )

        # -------------------------------------------------
        # STEP 5C: VALIDATE CANDIDATE CHUNKS
        # -------------------------------------------------

        self._validate_chunks(chunks)

        if not chunks:
            return []

        # -------------------------------------------------
        # STEP 5D: BUILD QUERY-DOCUMENT PAIRS
        # -------------------------------------------------

        pairs = [
            [
                original_query,
                chunk["chunk_text"],
            ]
            for chunk in chunks
        ]

        # -------------------------------------------------
        # STEP 5E: GENERATE CROSS-ENCODER SCORES
        # -------------------------------------------------

        try:

            scores = self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )

            scores = np.asarray(
                scores,
                dtype=np.float32,
            ).reshape(-1)

            if len(scores) != len(chunks):

                raise RerankerError(
                    "Cross-Encoder returned an unexpected "
                    "number of relevance scores."
                )

            if not np.all(np.isfinite(scores)):

                raise RerankerError(
                    "Cross-Encoder returned invalid scores."
                )

        except RerankerError:
            raise

        except Exception as error:

            raise RerankerError(
                f"Cross-Encoder prediction failed: {error}"
            ) from error

        # -------------------------------------------------
        # STEP 5F: ATTACH SCORES TO ORIGINAL CHUNKS
        # -------------------------------------------------

        reranked_chunks = []

        for chunk, score in zip(chunks, scores):

            updated_chunk = chunk.copy()

            updated_chunk["rerank_score"] = float(
                score
            )

            reranked_chunks.append(
                updated_chunk
            )

        # -------------------------------------------------
        # STEP 5G: SORT BY RELEVANCE SCORE
        # -------------------------------------------------

        reranked_chunks.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        # -------------------------------------------------
        # STEP 5H: ASSIGN RERANKING POSITIONS
        # -------------------------------------------------

        for rank, chunk in enumerate(
            reranked_chunks,
            start=1,
        ):

            chunk["rerank_rank"] = rank

        # -------------------------------------------------
        # STEP 5I: APPLY TOP K
        # -------------------------------------------------

        if top_k is not None:

            reranked_chunks = reranked_chunks[:top_k]

        return reranked_chunks

    # -----------------------------------------------------
    # STEP 6: INDEX INFORMATION
    # -----------------------------------------------------

    def get_index_info(self) -> dict[str, Any]:
        """Return Cross-Encoder configuration information."""

        return {
            "model_name": self.model_name,
            "batch_size": self.batch_size,
            "model_type": "CrossEncoder",
            "ranking_method": "query_document_joint_scoring",
            "score_type": "raw_cross_encoder_logit",
        }
