
"""
Query Rewriter

Responsibilities:
1. Validate the original user query.
2. Build a search-optimised rewriting prompt.
3. Use an LLM to rewrite the query.
4. Preserve the original question's intent.
5. Avoid introducing unsupported facts.
6. Return a clean rewritten query.
7. Handle LLM and validation errors.
"""

from src.generation.llm_client import (
    LLMClient,
    LLMClientError,
)


class QueryRewriterError(Exception):
    """Raised when query rewriting fails."""


class QueryRewriter:
    """Rewrite natural-language questions for better retrieval."""

    def __init__(self) -> None:

        self.llm_client = LLMClient()

        print(
            "Query rewriter initialized successfully."
        )

    def _build_system_prompt(self) -> str:
        """Build instructions for the query rewriting LLM."""

        return """
You are a query rewriting component in a Retrieval
Augmented Generation (RAG) application.

Your task is to transform a user's original question
into a concise, search-optimised query.

Follow these rules:

1. Preserve the original question's intent.
2. Identify the main subject and information need.
3. Include useful keywords and relevant synonyms.
4. Preserve important names, dates, numbers and entities.
5. Do not invent facts or assumptions.
6. Do not answer the user's question.
7. Do not provide explanations or commentary.
8. Return only one rewritten search query.
9. Keep the rewritten query concise and meaningful.
10. Do not change the scope of the original question.
"""

    def _build_user_prompt(
        self,
        query: str,
    ) -> str:
        """Build the user prompt containing the original query."""

        return f"""
Rewrite the following user question into a
search-optimised query.

Original question:
{query}

Return only the rewritten query.
"""

    def rewrite_query(
        self,
        query: str,
    ) -> str:
        """
        Rewrite a user question for document retrieval.

        Parameters:
            query:
                Original natural-language question.

        Returns:
            Search-optimised rewritten query.
        """

        # -------------------------------------------------
        # STEP 1: VALIDATE ORIGINAL QUERY
        # -------------------------------------------------

        if not isinstance(query, str) or not query.strip():
            raise QueryRewriterError(
                "Query must be a non-empty string."
            )

        original_query = query.strip()

        # -------------------------------------------------
        # STEP 2: BUILD REWRITING PROMPTS
        # -------------------------------------------------

        system_prompt = self._build_system_prompt()

        user_prompt = self._build_user_prompt(
            original_query
        )

        try:

            # -------------------------------------------------
            # STEP 3: CALL LLM
            # -------------------------------------------------

            rewritten_query = (
                self.llm_client.generate_response(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
            )

            # -------------------------------------------------
            # STEP 4: VALIDATE LLM RESPONSE
            # -------------------------------------------------

            if (
                not isinstance(rewritten_query, str)
                or not rewritten_query.strip()
            ):
                raise QueryRewriterError(
                    "LLM returned an empty rewritten query."
                )

            rewritten_query = rewritten_query.strip()

            # -------------------------------------------------
            # STEP 5: RETURN REWRITTEN QUERY
            # -------------------------------------------------

            return rewritten_query

        except LLMClientError as error:

            raise QueryRewriterError(
                f"Query rewriting failed: {error}"
            ) from error

        except QueryRewriterError:
            raise

        except Exception as error:

            raise QueryRewriterError(
                f"Unexpected query rewriting error: {error}"
            ) from error
