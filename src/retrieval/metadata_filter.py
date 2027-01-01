
"""
Metadata Filter

Responsibilities:
1. Filter document chunks using metadata.
2. Support source-file filtering.
3. Support page-number filtering.
4. Support page-range filtering.
5. Support chunk-ID filtering.
6. Preserve original chunk information.
7. Validate filter inputs.
"""

from typing import Any


class MetadataFilterError(Exception):
    """Raised when metadata filtering fails."""


class MetadataFilter:
    """Filter document chunks using metadata."""

    ALLOWED_FILTERS = {
        "source_file",
        "page_number",
        "min_page",
        "max_page",
        "chunk_id",
    }

    def __init__(self) -> None:
        print("Metadata filter initialized successfully.")

    def filter_chunks(
        self,
        chunks: list[dict[str, Any]],
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return chunks matching the supplied metadata filters.

        Supported filters:
            source_file: Exact filename.
            page_number: Exact page number.
            min_page: Minimum page number, inclusive.
            max_page: Maximum page number, inclusive.
            chunk_id: Exact chunk identifier.

        Multiple filters are combined using AND logic.
        """

        if not isinstance(chunks, list):
            raise MetadataFilterError(
                "Chunks must be provided as a list."
            )

        if filters is None:
            filters = {}

        if not isinstance(filters, dict):
            raise MetadataFilterError(
                "Filters must be provided as a dictionary."
            )

        unknown_filters = (
            set(filters.keys()) - self.ALLOWED_FILTERS
        )

        if unknown_filters:
            raise MetadataFilterError(
                f"Unsupported metadata filters: "
                f"{sorted(unknown_filters)}"
            )

        # Validate page-number filters.
        for key in ("page_number", "min_page", "max_page"):

            value = filters.get(key)

            if value is not None:

                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 1
                ):
                    raise MetadataFilterError(
                        f"{key} must be a positive integer."
                    )

        min_page = filters.get("min_page")
        max_page = filters.get("max_page")

        if (
            min_page is not None
            and max_page is not None
            and min_page > max_page
        ):
            raise MetadataFilterError(
                "min_page cannot be greater than max_page."
            )

        # Validate text-based filters.
        for key in ("source_file", "chunk_id"):

            value = filters.get(key)

            if value is not None:

                if (
                    not isinstance(value, str)
                    or not value.strip()
                ):
                    raise MetadataFilterError(
                        f"{key} must be a non-empty string."
                    )

        filtered_chunks = []

        for chunk in chunks:

            if not isinstance(chunk, dict):
                raise MetadataFilterError(
                    "Every chunk must be a dictionary."
                )

            if self._matches_filters(chunk, filters):
                filtered_chunks.append(chunk)

        return filtered_chunks

    def _matches_filters(
        self,
        chunk: dict[str, Any],
        filters: dict[str, Any],
    ) -> bool:
        """Check whether one chunk satisfies every filter."""

        source_file = filters.get("source_file")

        if (
            source_file is not None
            and chunk.get("source_file") != source_file
        ):
            return False

        chunk_id = filters.get("chunk_id")

        if (
            chunk_id is not None
            and chunk.get("chunk_id") != chunk_id
        ):
            return False

        page_number = filters.get("page_number")

        if (
            page_number is not None
            and chunk.get("page_number") != page_number
        ):
            return False

        min_page = filters.get("min_page")

        if min_page is not None:

            chunk_page = chunk.get("page_number")

            if (
                not isinstance(chunk_page, int)
                or chunk_page < min_page
            ):
                return False

        max_page = filters.get("max_page")

        if max_page is not None:

            chunk_page = chunk.get("page_number")

            if (
                not isinstance(chunk_page, int)
                or chunk_page > max_page
            ):
                return False

        return True
