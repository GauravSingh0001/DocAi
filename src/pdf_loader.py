"""
pdf_loader.py - PDF Document Parser with Page-Level Metadata.

Extracts text page-by-page from PDF files and binds metadata
(doc_name, page_number) to each page for full lineage tracking.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass
class PageDocument:
    """Represents a single PDF page with its extracted text and metadata.

    Attributes:
        doc_name: The source PDF filename (without path).
        page_number: 1-indexed page number within the PDF.
        text: Raw extracted text content from the page.
        source_path: Full absolute path to the source PDF file.
    """

    doc_name: str
    page_number: int
    text: str
    source_path: str = field(default="")

    def is_empty(self) -> bool:
        """Returns True if the page contains no meaningful text content."""
        return not self.text or not self.text.strip()


class PDFLoader:
    """Loads and parses PDF files from a directory, extracting page-level text.

    Supports single-file loading and directory batch loading. All extracted
    pages carry full metadata for downstream chunk lineage tracking.

    Args:
        data_dir: Path to the directory containing PDF files.
            Defaults to the ``data/`` folder relative to the project root.

    Example:
        >>> loader = PDFLoader(data_dir="./data")
        >>> pages = loader.load_all()
        >>> print(pages[0].doc_name, pages[0].page_number)
    """

    SUPPORTED_EXTENSION: str = ".pdf"

    def __init__(self, data_dir: str = "./data") -> None:
        self.data_dir = Path(data_dir).resolve()
        logger.info("PDFLoader initialized. Data directory: %s", self.data_dir)

    def _extract_pages(self, pdf_path: Path) -> List[PageDocument]:
        """Extracts all pages from a single PDF file.

        Args:
            pdf_path: Absolute path to the PDF file.

        Returns:
            A list of :class:`PageDocument` instances, one per page.
            Pages with empty/whitespace-only text are included but
            flagged via :meth:`PageDocument.is_empty`.

        Raises:
            FileNotFoundError: If ``pdf_path`` does not exist on disk.
            Exception: Propagates unexpected pypdf errors after logging them.
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        doc_name = pdf_path.name
        pages: List[PageDocument] = []

        try:
            reader = PdfReader(str(pdf_path))
            total_pages = len(reader.pages)
            logger.info("Parsing '%s' (%d pages)...", doc_name, total_pages)

            for i, page in enumerate(reader.pages):
                page_number = i + 1  # 1-indexed
                try:
                    raw_text: str = page.extract_text() or ""
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Failed to extract text from page %d of '%s': %s",
                        page_number,
                        doc_name,
                        exc,
                    )
                    raw_text = ""

                pages.append(
                    PageDocument(
                        doc_name=doc_name,
                        page_number=page_number,
                        text=raw_text,
                        source_path=str(pdf_path),
                    )
                )

            non_empty = sum(1 for p in pages if not p.is_empty())
            logger.info(
                "Extracted %d pages (%d non-empty) from '%s'.",
                total_pages,
                non_empty,
                doc_name,
            )
        except Exception as exc:
            logger.error("Critical error parsing '%s': %s", doc_name, exc)
            raise

        return pages

    def load_file(self, file_path: str) -> List[PageDocument]:
        """Loads and parses a single PDF file.

        Args:
            file_path: Path (absolute or relative) to the PDF file.

        Returns:
            List of :class:`PageDocument` objects extracted from the file.
        """
        path = Path(file_path).resolve()
        return self._extract_pages(path)

    def load_files(self, file_paths: List[Path]) -> List[PageDocument]:
        """Loads and parses a specific list of PDF files.

        Args:
            file_paths: List of Paths to the PDF files to process.

        Returns:
            Flat list of :class:`PageDocument` objects from all PDFs.
        """
        all_pages: List[PageDocument] = []
        for pdf_path in file_paths:
            try:
                pages = self._extract_pages(pdf_path)
                all_pages.extend(pages)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Skipping '%s' due to unrecoverable error: %s",
                    pdf_path.name,
                    exc,
                )

        logger.info(
            "Total pages loaded across specific documents: %d", len(all_pages)
        )
        return all_pages

    def load_all(self, data_dir: Optional[str] = None) -> List[PageDocument]:
        """Loads and parses all PDF files found in the configured directory.

        Args:
            data_dir: Optional override for the data directory. Uses the
                instance's ``data_dir`` if not provided.

        Returns:
            Flat list of :class:`PageDocument` objects from all PDFs,
            ordered by filename then page number.

        Raises:
            FileNotFoundError: If the data directory does not exist.
        """
        target_dir = Path(data_dir).resolve() if data_dir else self.data_dir

        if not target_dir.exists():
            raise FileNotFoundError(
                f"Data directory not found: {target_dir}. "
                "Please create it and place PDF files inside."
            )

        pdf_files = sorted(target_dir.glob(f"*{self.SUPPORTED_EXTENSION}"))

        if not pdf_files:
            logger.warning(
                "No PDF files found in '%s'. "
                "Please place .pdf files in the data directory.",
                target_dir,
            )
            return []

        logger.info("Found %d PDF file(s) in '%s'.", len(pdf_files), target_dir)

        all_pages: List[PageDocument] = []
        for pdf_path in pdf_files:
            try:
                pages = self._extract_pages(pdf_path)
                all_pages.extend(pages)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Skipping '%s' due to unrecoverable error: %s",
                    pdf_path.name,
                    exc,
                )

        logger.info(
            "Total pages loaded across all documents: %d", len(all_pages)
        )
        return all_pages
