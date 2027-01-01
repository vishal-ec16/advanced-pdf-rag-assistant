"""
Embedding Generator

Responsibilities:
1. Load a pretrained Sentence Transformer model.
2. Accept text chunks from the chunking module.
3. Generate numerical embeddings for each chunk.
4. Normalize embedding vectors.
5. Validate embedding dimensions and numerical values.
6. Return embeddings with their associated chunk metadata.
7. Provide embedding generation statistics.
"""

from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingGeneratorError(Exception):
    """Raised when embedding generation fails."""


class EmbeddingGenerator:
    """Generate semantic embeddings for document chunks."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:

        if not model_name:
            raise EmbeddingGeneratorError(
                "Embedding model name cannot be empty."
            )

        if not isinstance(batch_size, int) or batch_size <= 0:
            raise EmbeddingGeneratorError(
                "Batch size must be a positive integer."
            )

        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device

        try:
            print(f"Loading embedding model: {model_name}")

            if device is None:
                self.model = SentenceTransformer(model_name)
            else:
                self.model = SentenceTransformer(
                    model_name,
                    device=device,
                )

            self.embedding_dimension = (
                self.model.get_embedding_dimension()
            )

            if not self.embedding_dimension:
                raise EmbeddingGeneratorError(
                    "Could not determine embedding dimension."
                )

            print("Embedding model loaded successfully.")

            print(
                f"Embedding dimension: "
                f"{self.embedding_dimension}"
            )

            print(
                f"Model device: {self.model.device}"
            )

        except EmbeddingGeneratorError:
            raise

        except Exception as error:
            raise EmbeddingGeneratorError(
                f"Failed to load embedding model: {error}"
            ) from error

    def generate_embeddings(
        self,
        chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Generate one normalized embedding per text chunk.
        """

        if not isinstance(chunks, list) or not chunks:
            raise EmbeddingGeneratorError(
                "A non-empty list of chunks is required."
            )

        texts = []

        for index, chunk in enumerate(chunks):

            if not isinstance(chunk, dict):
                raise EmbeddingGeneratorError(
                    f"Invalid chunk at position {index}."
                )

            chunk_text = chunk.get("chunk_text")

            if not isinstance(chunk_text, str) or not chunk_text.strip():
                raise EmbeddingGeneratorError(
                    f"Chunk at position {index} has no valid text."
                )

            texts.append(chunk_text)

        try:

            print(
                f"\nGenerating embeddings for "
                f"{len(texts)} chunks..."
            )

            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            embeddings = np.asarray(
                embeddings,
                dtype=np.float32,
            )

        except Exception as error:

            raise EmbeddingGeneratorError(
                f"Embedding generation failed: {error}"
            ) from error

        # -------------------------------------------------
        # Validate generated embeddings
        # -------------------------------------------------

        if embeddings.ndim != 2:
            raise EmbeddingGeneratorError(
                "Embeddings must be a two-dimensional matrix."
            )

        if embeddings.shape[0] != len(chunks):
            raise EmbeddingGeneratorError(
                "Number of embeddings does not match chunk count."
            )

        if embeddings.shape[1] != self.embedding_dimension:
            raise EmbeddingGeneratorError(
                "Unexpected embedding dimension generated."
            )

        if not np.isfinite(embeddings).all():
            raise EmbeddingGeneratorError(
                "Embeddings contain invalid numerical values."
            )

        # -------------------------------------------------
        # Calculate embedding statistics
        # -------------------------------------------------

        vector_norms = np.linalg.norm(
            embeddings,
            axis=1,
        )

        embedding_summary = {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dimension,
            "total_chunks": len(chunks),
            "embedding_shape": tuple(embeddings.shape),
            "data_type": str(embeddings.dtype),
            "normalized": True,
            "minimum_vector_norm": float(
                vector_norms.min()
            ),
            "maximum_vector_norm": float(
                vector_norms.max()
            ),
            "average_vector_norm": float(
                vector_norms.mean()
            ),
        }

        return {
            "chunks": chunks,
            "embeddings": embeddings,
            "embedding_summary": embedding_summary,
        }


    def generate_query_embedding(self,query: str,) -> np.ndarray:
            
        """
        Generate a normalized embedding for a user query.
        """

        if not isinstance(query, str) or not query.strip():
            raise EmbeddingGeneratorError(
                "Query must be a non-empty string."
            )

        try:

            query_embedding = self.model.encode(
                query.strip(),
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            query_embedding = np.asarray(
                query_embedding,
                dtype=np.float32,
            )

            if query_embedding.shape != (
                self.embedding_dimension,
            ):
                raise EmbeddingGeneratorError(
                    "Unexpected query embedding dimension."
                )

            if not np.isfinite(query_embedding).all():
                raise EmbeddingGeneratorError(
                    "Query embedding contains invalid values."
                )

            return query_embedding

        except EmbeddingGeneratorError:
            raise

        except Exception as error:
            raise EmbeddingGeneratorError(
                f"Query embedding generation failed: {error}"
            ) from error