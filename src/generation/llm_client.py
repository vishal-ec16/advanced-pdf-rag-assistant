
"""
OpenAI LLM Client

Responsibilities:
1. Load API configuration from environment variables.
2. Initialize the OpenAI client.
3. Send prompts to the LLM.
4. Extract generated response text.
5. Handle API and response errors.
6. Keep API communication separate from RAG logic.
"""

import os

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


class LLMClientError(Exception):
    """Raised when an LLM API operation fails."""


class LLMClient:
    """Reusable interface for OpenAI text generation."""

    def __init__(self) -> None:

        # -------------------------------------------------
        # STEP 1: Load environment configuration
        # -------------------------------------------------

        load_dotenv()

        self.api_key = os.getenv("OPENAI_API_KEY")

        self.model = os.getenv(
            "OPENAI_MODEL",
            "gpt-6-luna",
        )

        if not self.api_key:
            raise LLMClientError(
                "OPENAI_API_KEY is missing. "
                "Configure it in your .env file."
            )

        if not self.model:
            raise LLMClientError(
                "OPENAI_MODEL cannot be empty."
            )

        # -------------------------------------------------
        # STEP 2: Initialize OpenAI client
        # -------------------------------------------------

        try:

            self.client = OpenAI(
                api_key=self.api_key,
            )

        except Exception as error:

            raise LLMClientError(
                f"Failed to initialize OpenAI client: {error}"
            ) from error

        print("OpenAI LLM client initialized successfully.")
        print(f"Configured model: {self.model}")

    # -----------------------------------------------------
    # STEP 3: Generate response
    # -----------------------------------------------------

    def generate_response(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """
        Send prompts to the OpenAI Responses API
        and return generated text.
        """

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise LLMClientError(
                "System prompt must be a non-empty string."
            )

        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise LLMClientError(
                "User prompt must be a non-empty string."
            )

        try:

            response = self.client.responses.create(
                model=self.model,
                instructions=system_prompt,
                input=user_prompt,
            )

            # -------------------------------------------------
            # STEP 4: Extract generated text
            # -------------------------------------------------

            generated_text = response.output_text

            if not generated_text or not generated_text.strip():

                raise LLMClientError(
                    "The LLM returned an empty response."
                )

            return generated_text.strip()

        except LLMClientError:
            raise

        except OpenAIError as error:

            raise LLMClientError(
                f"OpenAI API request failed: {error}"
            ) from error

        except Exception as error:

            raise LLMClientError(
                f"Unexpected LLM generation error: {error}"
            ) from error
