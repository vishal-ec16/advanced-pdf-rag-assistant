
"""
RAG Answer Generator

Responsibilities:
1. Validate user queries.
2. Validate retrieved chunks.
3. Support semantic, hybrid and reranked results.
4. Validate document relevance before generation.
5. Build grounded prompts.
6. Generate answers through the LLM.
7. Preserve source metadata and retrieval scores.
8. Return structured source citations.
9. Handle unsupported questions.
"""

from typing import Any

from src.generation.prompt_builder import (
    RAGPromptBuilder,
    PromptBuilderError,
)

from src.generation.llm_client import (
    LLMClient,
    LLMClientError,
)


class AnswerGeneratorError(Exception):
    """Raised when RAG answer generation fails."""


class RAGAnswerGenerator:
    """Generate grounded answers with document references."""

    def __init__(
        self,
        similarity_threshold: float = 0.30,
        rerank_threshold: float = 0.0,
    ) -> None:

        # -------------------------------------------------
        # STEP 1: VALIDATE CONFIGURATION
        # -------------------------------------------------

        if (
            isinstance(similarity_threshold, bool)
            or not isinstance(
                similarity_threshold,
                (int, float),
            )
            or not 0 <= similarity_threshold <= 1
        ):
            raise AnswerGeneratorError(
                "Similarity threshold must be between 0 and 1."
            )

        if (
            isinstance(rerank_threshold, bool)
            or not isinstance(
                rerank_threshold,
                (int, float),
            )
        ):
            raise AnswerGeneratorError(
                "Rerank threshold must be numeric."
            )

        self.similarity_threshold = float(
            similarity_threshold
        )

        self.rerank_threshold = float(
            rerank_threshold
        )

        self.prompt_builder = RAGPromptBuilder()
        self.llm_client = LLMClient()

        print(
            "RAG answer generator initialized successfully."
        )

        print(
            f"Similarity threshold: "
            f"{self.similarity_threshold}"
        )

        print(
            f"Reranker threshold: "
            f"{self.rerank_threshold}"
        )

    # -----------------------------------------------------
    # STEP 2: VALIDATE CHUNK SCORES
    # -----------------------------------------------------

    def _validate_score(
        self,
        score: Any,
        score_name: str,
    ) -> None:

        if score is None:
            return

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
        ):
            raise AnswerGeneratorError(
                f"{score_name} must be numeric or None."
            )

        if score != score:
            raise AnswerGeneratorError(
                f"{score_name} cannot be NaN."
            )

        if score in (float("inf"), float("-inf")):
            raise AnswerGeneratorError(
                f"{score_name} must be finite."
            )

    # -----------------------------------------------------
    # STEP 3: DETERMINE CHUNK RELEVANCE
    # -----------------------------------------------------

    def _is_relevant(
        self,
        chunk: dict[str, Any],
    ) -> bool:
        """
        Determine relevance using the strongest available
        retrieval evidence.

        Priority:

        1. Cross-Encoder rerank score.
        2. Semantic similarity score.
        3. BM25 alone is insufficient.

        When a rerank score exists, semantic and BM25 scores
        cannot override the Cross-Encoder decision.
        """

        rerank_score = chunk.get(
            "rerank_score"
        )

        similarity_score = chunk.get(
            "similarity_score"
        )

        bm25_score = chunk.get(
            "bm25_score"
        )

        self._validate_score(
            rerank_score,
            "Rerank score",
        )

        self._validate_score(
            similarity_score,
            "Similarity score",
        )

        self._validate_score(
            bm25_score,
            "BM25 score",
        )

        # -------------------------------------------------
        # CASE 1: CROSS-ENCODER SCORE AVAILABLE
        # -------------------------------------------------

        if rerank_score is not None:

            return (
                rerank_score >= self.rerank_threshold
            )

        # -------------------------------------------------
        # CASE 2: SEMANTIC SCORE AVAILABLE
        # -------------------------------------------------

        if similarity_score is not None:

            return (
                similarity_score
                >= self.similarity_threshold
            )

        # -------------------------------------------------
        # CASE 3: BM25-ONLY RESULT
        # -------------------------------------------------

        # A positive BM25 score only indicates keyword overlap.
        # It is not sufficient evidence for answer generation.

        return False

    # -----------------------------------------------------
    # STEP 4: VALIDATE RETRIEVED CHUNKS
    # -----------------------------------------------------

    def _validate_chunks(
        self,
        retrieved_chunks: list[dict[str, Any]],
    ) -> None:

        if not isinstance(retrieved_chunks, list):
            raise AnswerGeneratorError(
                "Retrieved chunks must be a list."
            )

        for index, chunk in enumerate(retrieved_chunks):

            if not isinstance(chunk, dict):
                raise AnswerGeneratorError(
                    f"Chunk at index {index} "
                    "must be a dictionary."
                )

            required_fields = (
                "chunk_text",
                "source_file",
                "page_number",
                "chunk_id",
            )

            for field in required_fields:

                if field not in chunk:
                    raise AnswerGeneratorError(
                        f"Retrieved chunk at index {index} "
                        f"is missing '{field}'."
                    )

            if (
                not isinstance(chunk["chunk_text"], str)
                or not chunk["chunk_text"].strip()
            ):
                raise AnswerGeneratorError(
                    f"Chunk at index {index} "
                    "contains empty text."
                )

            if (
                not isinstance(chunk["chunk_id"], str)
                or not chunk["chunk_id"].strip()
            ):
                raise AnswerGeneratorError(
                    f"Chunk at index {index} "
                    "has an invalid chunk_id."
                )

    # -----------------------------------------------------
    # STEP 5: GENERATE ANSWER
    # -----------------------------------------------------

    def generate_answer(
        self,
        query: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:

        # -------------------------------------------------
        # STEP 5A: VALIDATE INPUT
        # -------------------------------------------------

        if (
            not isinstance(query, str)
            or not query.strip()
        ):
            raise AnswerGeneratorError(
                "Query must be a non-empty string."
            )

        self._validate_chunks(
            retrieved_chunks
        )

        # -------------------------------------------------
        # STEP 5B: FILTER RELEVANT CHUNKS
        # -------------------------------------------------

        relevant_chunks = []

        rejected_chunks = []

        for chunk in retrieved_chunks:

            if self._is_relevant(chunk):

                relevant_chunks.append(chunk)

            else:

                rejected_chunks.append(chunk)

        # -------------------------------------------------
        # STEP 5C: BUILD RELEVANCE DIAGNOSTICS
        # -------------------------------------------------

        relevance_diagnostics = {
            "rerank_threshold": self.rerank_threshold,
            "similarity_threshold": (
                self.similarity_threshold
            ),
            "accepted_chunk_ids": [
                chunk["chunk_id"]
                for chunk in relevant_chunks
            ],
            "rejected_chunk_ids": [
                chunk["chunk_id"]
                for chunk in rejected_chunks
            ],
            "accepted_rerank_scores": [
                chunk.get("rerank_score")
                for chunk in relevant_chunks
            ],
            "rejected_rerank_scores": [
                chunk.get("rerank_score")
                for chunk in rejected_chunks
            ],
        }

        # -------------------------------------------------
        # STEP 5D: HANDLE NO RELEVANT CONTEXT
        # -------------------------------------------------

        if not relevant_chunks:

            return {
                "query": query,
                "answer": (
                    "I could not find sufficiently relevant "
                    "information in the provided document "
                    "to answer this question."
                ),
                "retrieved_chunk_count": len(
                    retrieved_chunks
                ),
                "relevant_chunk_count": 0,
                "sources": [],
                "relevance_diagnostics": (
                    relevance_diagnostics
                ),
                "status": "not_found",
            }

        try:

            # -------------------------------------------------
            # STEP 5E: BUILD GROUNDED PROMPT
            # -------------------------------------------------

            prompts = self.prompt_builder.build_prompt(
                query=query,
                retrieved_chunks=relevant_chunks,
            )

            # -------------------------------------------------
            # STEP 5F: GENERATE ANSWER
            # -------------------------------------------------

            answer = self.llm_client.generate_response(
                system_prompt=prompts["system_prompt"],
                user_prompt=prompts["user_prompt"],
            )

            # -------------------------------------------------
            # STEP 5G: CONSTRUCT SOURCE REFERENCES
            # -------------------------------------------------

            sources = []

            seen_sources = set()

            for chunk in relevant_chunks:

                source_key = (
                    chunk["source_file"],
                    chunk["page_number"],
                    chunk["chunk_id"],
                )

                if source_key in seen_sources:
                    continue

                seen_sources.add(source_key)

                sources.append({
                    "source_file": chunk["source_file"],
                    "page_number": chunk["page_number"],
                    "chunk_id": chunk["chunk_id"],
                    "similarity_score": chunk.get(
                        "similarity_score"
                    ),
                    "bm25_score": chunk.get(
                        "bm25_score"
                    ),
                    "semantic_rank": chunk.get(
                        "semantic_rank"
                    ),
                    "keyword_rank": chunk.get(
                        "keyword_rank"
                    ),
                    "hybrid_rank": chunk.get(
                        "hybrid_rank"
                    ),
                    "rrf_score": chunk.get(
                        "rrf_score"
                    ),
                    "rerank_score": chunk.get(
                        "rerank_score"
                    ),
                    "rerank_rank": chunk.get(
                        "rerank_rank"
                    ),
                })

            # -------------------------------------------------
            # STEP 5H: RETURN STRUCTURED RESULT
            # -------------------------------------------------

            return {
                "query": query,
                "answer": answer,
                "retrieved_chunk_count": len(
                    retrieved_chunks
                ),
                "relevant_chunk_count": len(
                    relevant_chunks
                ),
                "sources": sources,
                "relevance_diagnostics": (
                    relevance_diagnostics
                ),
                "status": "success",
            }

        except (
            PromptBuilderError,
            LLMClientError,
        ) as error:

            raise AnswerGeneratorError(
                f"Answer generation failed: {error}"
            ) from error
