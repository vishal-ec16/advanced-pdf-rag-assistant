
"""
PDF Loader

Responsibilities:
1. Validate the PDF file path.
2. Open a PDF using PyMuPDF.
3. Extract document-level metadata.
4. Extract text page by page.
5. Preserve original page numbers.
6. Return structured data for downstream RAG components.
7. Handle invalid, missing and password-protected PDFs.
"""

from pathlib import Path
from typing import Any

import pymupdf


class PDFLoaderError(Exception):
    """Raised when a PDF cannot be loaded or processed."""


class PDFLoader:
    """Load PDF documents and extract page-level text."""

    # ---------------------------------------------------------
    # SECTION 1: INITIALIZATION
    # ---------------------------------------------------------

    def __init__(self) -> None:
        """Initialize the PDF loader."""
        self.supported_extension = ".pdf"

    # ---------------------------------------------------------
    # SECTION 2: VALIDATE PDF PATH
    # ---------------------------------------------------------

    def validate_pdf_path(self, pdf_path: str | Path) -> Path:
        """
        Validate the supplied PDF path.

        Checks:
        - Path is not empty.
        - File exists.
        - Path points to a file.
        - File has a PDF extension.
        """

        if not pdf_path:
            raise PDFLoaderError("PDF path cannot be empty.")

        path = Path(pdf_path).expanduser()

        if not path.exists():
            raise PDFLoaderError(
                f"PDF file does not exist: {path}"
            )

        if not path.is_file():
            raise PDFLoaderError(
                f"Provided path is not a file: {path}"
            )

        if path.suffix.lower() != self.supported_extension:
            raise PDFLoaderError(
                f"Unsupported file type: {path.suffix}. "
                "Only PDF files are supported."
            )

        return path.resolve()

    # ---------------------------------------------------------
    # SECTION 3: EXTRACT DOCUMENT METADATA
    # ---------------------------------------------------------

    @staticmethod
    def extract_metadata(
        pdf_document: pymupdf.Document,
        pdf_path: Path
    ) -> dict[str, Any]:
        """
        Extract document-level metadata.

        Metadata may include title, author, subject,
        creation date and other PDF properties.
        """

        pdf_metadata = pdf_document.metadata or {}

        return {
            "filename": pdf_path.name,
            "file_size_bytes": pdf_path.stat().st_size,
            "page_count": len(pdf_document),
            "title": pdf_metadata.get("title"),
            "author": pdf_metadata.get("author"),
            "subject": pdf_metadata.get("subject"),
            "keywords": pdf_metadata.get("keywords"),
            "creator": pdf_metadata.get("creator"),
            "producer": pdf_metadata.get("producer"),
            "creation_date": pdf_metadata.get("creationDate"),
            "modification_date": pdf_metadata.get("modDate"),
        }

    # ---------------------------------------------------------
    # SECTION 4: EXTRACT TEXT FROM INDIVIDUAL PAGES
    # ---------------------------------------------------------

    @staticmethod
    def extract_pages(
        pdf_document: pymupdf.Document,
        filename: str
    ) -> list[dict[str, Any]]:
        """
        Extract text from every PDF page.

        Page numbering starts at 1 for user-friendly
        source citations.
        """

        extracted_pages = []

        for page_index in range(len(pdf_document)):

            page = pdf_document.load_page(page_index)

            # Extract selectable text from the current page.
            page_text = page.get_text("text")

            # Remove unnecessary leading/trailing whitespace.
            page_text = page_text.strip()

            words = page_text.split()

            page_information = {
                "source_file": filename,
                "page_number": page_index + 1,
                "text": page_text,
                "char_count": len(page_text),
                "word_count": len(words),
                "has_text": bool(page_text),
            }

            extracted_pages.append(page_information)

        return extracted_pages

    # ---------------------------------------------------------
    # SECTION 5: LOAD PDF
    # ---------------------------------------------------------

    def load_pdf(self, pdf_path: str | Path) -> dict[str, Any]:
        """
        Load a PDF and return structured document data.

        Returns:
            Dictionary containing:
            - metadata
            - pages
            - extraction_summary
        """

        validated_path = self.validate_pdf_path(pdf_path)

        try:

            with pymupdf.open(str(validated_path)) as pdf_document:

                # Check whether the PDF is password protected.
                if pdf_document.needs_pass:
                    raise PDFLoaderError(
                        f"PDF is password protected: "
                        f"{validated_path.name}"
                    )

                if len(pdf_document) == 0:
                    raise PDFLoaderError(
                        f"PDF contains no pages: "
                        f"{validated_path.name}"
                    )

                metadata = self.extract_metadata(
                    pdf_document,
                    validated_path
                )

                pages = self.extract_pages(
                    pdf_document,
                    validated_path.name
                )

                total_characters = sum(
                    page["char_count"] for page in pages
                )

                total_words = sum(
                    page["word_count"] for page in pages
                )

                pages_with_text = sum(
                    1 for page in pages if page["has_text"]
                )

                extraction_summary = {
                    "total_pages": len(pages),
                    "pages_with_text": pages_with_text,
                    "empty_pages": len(pages) - pages_with_text,
                    "total_characters": total_characters,
                    "total_words": total_words,
                    "has_extractable_text": total_characters > 0,
                }

                return {
                    "metadata": metadata,
                    "pages": pages,
                    "extraction_summary": extraction_summary,
                }

        except PDFLoaderError:
            raise

        except Exception as error:
            raise PDFLoaderError(
                f"Failed to process PDF "
                f"'{validated_path.name}': {error}"
            ) from error
