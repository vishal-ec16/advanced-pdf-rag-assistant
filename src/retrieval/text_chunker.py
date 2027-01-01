"""
Text Chunker

Responsibilities:
1. Accept processed page-level document data.
2. Divide page text into configurable word-based chunks.
3. Apply overlap between consecutive chunks.
4. Preserve source filename, source ID and page number.
5. Assign unique chunk IDs.
6. Return chunking statistics for inspection.
"""

from typing import Any


class TextChunkerError(Exception):
    """Raised when document chunking fails."""


class TextChunker:
    """Split processed document pages into overlapping text chunks."""

    def __init__(
        self,
        chunk_size: int = 120,
        chunk_overlap: int = 30,
    ) -> None:

        if not isinstance(chunk_size, int) or chunk_size <= 0:
            raise TextChunkerError(
                "Chunk size must be a positive integer."
            )

        if not isinstance(chunk_overlap, int) or chunk_overlap < 0:
            raise TextChunkerError(
                "Chunk overlap must be a non-negative integer."
            )

        if chunk_overlap >= chunk_size:
            raise TextChunkerError(
                "Chunk overlap must be smaller than chunk size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.step_size = chunk_size - chunk_overlap

    def chunk_page(
        self,
        page: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Create overlapping chunks from one processed page.
        """

        if not isinstance(page, dict):
            raise TextChunkerError(
                "Page information must be a dictionary."
            )

        text = page.get("text", "")

        if not isinstance(text, str):
            raise TextChunkerError(
                "Page text must be a string."
            )

        words = text.split()

        if not words:
            return []

        chunks = []

        start = 0
        page_chunk_index = 1

        while start < len(words):

            end = min(
                start + self.chunk_size,
                len(words)
            )

            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            chunks.append(
                {
                    "source_id": page["source_id"],
                    "source_file": page["source_file"],
                    "page_number": page["page_number"],
                    "page_chunk_index": page_chunk_index,
                    "chunk_start_word": start,
                    "chunk_end_word": end,
                    "chunk_text": chunk_text,
                    "word_count": len(chunk_words),
                    "char_count": len(chunk_text),
                }
            )

            if end == len(words):
                break

            start += self.step_size
            page_chunk_index += 1

        return chunks

    def chunk_document(
        self,
        processed_document: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Chunk all pages of a processed document.
        """

        if not isinstance(processed_document, dict):
            raise TextChunkerError(
                "Processed document must be a dictionary."
            )

        pages = processed_document.get("pages")

        if not isinstance(pages, list):
            raise TextChunkerError(
                "Processed document pages are missing or invalid."
            )

        if not pages:
            raise TextChunkerError(
                "Cannot chunk a document without pages."
            )

        all_chunks = []

        for page in pages:

            page_chunks = self.chunk_page(page)

            all_chunks.extend(page_chunks)

        # Assign a unique sequential ID across the document.
        for chunk_index, chunk in enumerate(all_chunks, start=1):

            chunk["chunk_id"] = (
                f"{processed_document['source_id']}"
                f"_chunk_{chunk_index:04d}"
            )

            chunk["chunk_index"] = chunk_index

        total_chunk_words = sum(
            chunk["word_count"] for chunk in all_chunks
        )

        original_word_count = sum(
            len(page["text"].split()) for page in pages
        )

        chunking_summary = {
            "source_id": processed_document["source_id"],
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "step_size": self.step_size,
            "total_pages": len(pages),
            "total_chunks": len(all_chunks),
            "original_word_count": original_word_count,
            "total_chunk_words": total_chunk_words,
            "average_chunk_words": (
                round(total_chunk_words / len(all_chunks), 2)
                if all_chunks else 0
            ),
        }

        return {
            "source_id": processed_document["source_id"],
            "chunks": all_chunks,
            "chunking_summary": chunking_summary,
        }