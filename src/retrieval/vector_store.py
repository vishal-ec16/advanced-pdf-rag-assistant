"""
FAISS Vector Store

Responsibilities:
1. Initialize a FAISS inner-product index.
2. Validate incoming embedding vectors.
3. Add document embeddings to the index.
4. Preserve chunk metadata in insertion order.
5. Perform similarity searches.
6. Return ranked results with original document references.
7. Provide vector index statistics.
"""

from typing import Any

import faiss
import numpy as np


class VectorStoreError(Exception):
    """Raised when vector indexing or searching fails."""


class FAISSVectorStore:
    """Store and search normalized document embeddings using FAISS."""

    def __init__(
        self,
        embedding_dimension: int,
    ) -> None:

        if (
            not isinstance(embedding_dimension, int)
            or embedding_dimension <= 0
        ):
            raise VectorStoreError(
                "Embedding dimension must be a positive integer."
            )

        self.embedding_dimension = embedding_dimension

        # Inner-product index.
        # Normalized vectors make inner product equivalent to
        # cosine similarity.
        self.index = faiss.IndexFlatIP(
            self.embedding_dimension
        )

        # Metadata position corresponds to the FAISS vector position.
        self.chunk_metadata: list[dict[str, Any]] = []

        print("FAISS vector index initialized successfully.")

        print(
            f"Index type: {type(self.index).__name__}"
        )

        print(
            f"Embedding dimension: "
            f"{self.embedding_dimension}"
        )

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        chunks: list[dict[str, Any]],
    ) -> None:
        """
        Add document embeddings and their metadata to FAISS.
        """

        if not isinstance(embeddings, np.ndarray):
            raise VectorStoreError(
                "Embeddings must be a NumPy array."
            )

        if not isinstance(chunks, list) or not chunks:
            raise VectorStoreError(
                "A non-empty chunk list is required."
            )

        if embeddings.ndim != 2:
            raise VectorStoreError(
                "Embeddings must be a two-dimensional matrix."
            )

        if embeddings.shape[0] != len(chunks):
            raise VectorStoreError(
                "Embedding count must match the chunk count."
            )

        if embeddings.shape[1] != self.embedding_dimension:
            raise VectorStoreError(
                "Embedding dimension does not match FAISS index."
            )

        if not np.isfinite(embeddings).all():
            raise VectorStoreError(
                "Embeddings contain invalid numerical values."
            )

        for index, chunk in enumerate(chunks):

            if not isinstance(chunk, dict):
                raise VectorStoreError(
                    f"Invalid chunk metadata at position {index}."
                )

            required_fields = [
                "chunk_id",
                "source_id",
                "source_file",
                "page_number",
                "chunk_text",
            ]

            for field in required_fields:

                if field not in chunk:
                    raise VectorStoreError(
                        f"Chunk {index} is missing field: {field}"
                    )

        # FAISS expects contiguous float32 vectors.
        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32,
        )

        # Verify that vectors are normalized.
        vector_norms = np.linalg.norm(
            embeddings,
            axis=1,
        )

        if not np.allclose(
            vector_norms,
            1.0,
            atol=1e-4,
        ):
            raise VectorStoreError(
                "All embeddings must be normalized."
            )

        try:

            # Add vectors to FAISS.
            self.index.add(embeddings)

            # Preserve metadata in exactly the same order.
            self.chunk_metadata.extend(chunks)

        except Exception as error:

            raise VectorStoreError(
                f"Failed to add embeddings to FAISS: {error}"
            ) from error

        print(
            f"Successfully added {len(embeddings)} vectors to FAISS."
        )

    def search(self, query_embedding: np.ndarray,top_k: int = 3,
    min_similarity_score: float | None = None,) -> list[dict[str, Any]]:
        """
        Retrieve the most similar document chunks.
        """

        if not isinstance(query_embedding, np.ndarray):
            raise VectorStoreError(
                "Query embedding must be a NumPy array."
            )

        if not isinstance(top_k, int) or top_k <= 0:
            raise VectorStoreError(
                "top_k must be a positive integer."
            )

        if (min_similarity_score is not None and not -1.0 <= min_similarity_score <= 1.0):
            raise VectorStoreError("Minimum similarity score must be between -1 and 1.")
        
        
        if self.index.ntotal == 0:
            raise VectorStoreError(
                "Cannot search an empty vector index."
            )

        query_vector = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        if query_vector.shape != (
            1,
            self.embedding_dimension,
        ):
            raise VectorStoreError(
                "Query embedding has an invalid shape."
            )

        if not np.isfinite(query_vector).all():
            raise VectorStoreError(
                "Query embedding contains invalid values."
            )

        # Normalize query defensively.
        query_norm = np.linalg.norm(query_vector)

        if query_norm == 0:
            raise VectorStoreError(
                "Query embedding cannot be a zero vector."
            )

        query_vector = query_vector / query_norm

        query_vector = np.ascontiguousarray(
            query_vector,
            dtype=np.float32,
        )

        # Do not request more results than indexed vectors.
        actual_top_k = min(
            top_k,
            self.index.ntotal,
        )

        try:

            similarity_scores, vector_indices = (
                self.index.search(
                    query_vector,
                    actual_top_k,
                )
            )

        except Exception as error:

            raise VectorStoreError(
                f"FAISS similarity search failed: {error}"
            ) from error

        search_results = []

        for rank, (score, vector_index) in enumerate(
            zip(
                similarity_scores[0],
                vector_indices[0],
            ),
            start=1,
        ):

            if vector_index < 0:
                continue
            if (min_similarity_score is not None and float(score) < min_similarity_score):
                    continue

            metadata = self.chunk_metadata[vector_index]

            result = {
                "rank": rank,
                "similarity_score": float(score),
                "faiss_index": int(vector_index),
                **metadata,
            }

            search_results.append(result)

        return search_results

    def get_index_info(self) -> dict[str, Any]:
        """Return useful FAISS index information."""

        return {
            "index_type": type(self.index).__name__,
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dimension,
            "metadata_count": len(self.chunk_metadata),
            "is_trained": self.index.is_trained,
        }