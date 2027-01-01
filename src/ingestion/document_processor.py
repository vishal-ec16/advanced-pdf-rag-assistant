"""
Document Processor

Responsibilities:
1. Accept structured output from PDFLoader.
2. Normalize extracted page text.
3. Preserve source filename and page numbers.
4. Generate a stable document identifier.
5. Build a document-level text representation.
6. Calculate processing statistics.
7. Return a consistent structure for downstream RAG components.
"""

import re
from pathlib import Path
from typing import Any


class DocumentProcessorError(Exception):
    """Raised when extracted document data cannot be processed."""


class DocumentProcessor:
    """Prepare extracted PDF content for downstream RAG components."""

    @staticmethod
    def generate_source_id(filename: str) -> str:
        """
        Generate a stable identifier from the source filename.

        Example:
        sample_business_knowledge_base.pdf
        becomes:
        sample_business_knowledge_base
        """

        source_id = Path(filename).stem.lower()

        source_id = re.sub(r"[^a-z0-9]+", "_", source_id)

        return source_id.strip("_")

    @staticmethod
    def normalize_text(text: str) -> str:
        """
        Normalize extracted text without removing meaningful content.

        1. Remove leading and trailing whitespace.
        2. Remove spaces and tabs at line endings.
        3. Replace repeated horizontal whitespace with one space.
        4. Limit excessive blank lines.
        """

        if not isinstance(text, str):
            raise DocumentProcessorError(
                "Page text must be a string."
            )

        text = text.replace("\r\n", "\n").replace("\r", "\n")

        text = re.sub(r"[ \t]+", " ", text)

        text = re.sub(r" *\n *", "\n", text)

        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def process_document(
        self,
        pdf_data: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Process the structured output returned by PDFLoader.
        """

        if not isinstance(pdf_data, dict):
            raise DocumentProcessorError(
                "PDF data must be provided as a dictionary."
            )

        metadata = pdf_data.get("metadata")
        pages = pdf_data.get("pages")

        if not isinstance(metadata, dict):
            raise DocumentProcessorError(
                "Document metadata is missing or invalid."
            )

        if not isinstance(pages, list) or not pages:
            raise DocumentProcessorError(
                "Document pages are missing or invalid."
            )

        filename = metadata.get("filename")

        if not filename:
            raise DocumentProcessorError(
                "Source filename is missing from document metadata."
            )

        source_id = self.generate_source_id(filename)

        processed_pages = []

        for page in pages:
            if not isinstance(page, dict):
                raise DocumentProcessorError(
                    "Invalid page information encountered."
                )

            page_number = page.get("page_number")
            page_text = page.get("text", "")

            if not isinstance(page_number, int) or page_number < 1:
                raise DocumentProcessorError(
                    "Every page must have a valid positive page number."
                )

            normalized_text = self.normalize_text(page_text)

            processed_pages.append(
                {
                    "source_id": source_id,
                    "source_file": filename,
                    "page_number": page_number,
                    "text": normalized_text,
                    "char_count": len(normalized_text),
                    "word_count": len(normalized_text.split()),
                    "has_text": bool(normalized_text),
                }
            )

        processed_pages.sort(
            key=lambda page: page["page_number"]
        )

        document_text = "\n\n".join(
            page["text"]
            for page in processed_pages
            if page["text"]
        )

        processing_summary = {
            "total_pages": len(processed_pages),
            "pages_with_text": sum(
                1 for page in processed_pages if page["has_text"]
            ),
            "empty_pages": sum(
                1 for page in processed_pages if not page["has_text"]
            ),
            "total_characters": len(document_text),
            "total_words": len(document_text.split()),
            "source_id": source_id,
        }

        return {
            "source_id": source_id,
            "metadata": metadata,
            "pages": processed_pages,
            "full_text": document_text,
            "processing_summary": processing_summary,
        }