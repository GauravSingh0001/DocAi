"""
chunker.py - Sliding-Window Text Chunker with Metadata Lineage.

Splits page-level text into overlapping chunks while preserving
parent metadata (doc_name, page_number) for full citation traceability.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import List

from src.pdf_loader import PageDocument

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class TextChunk:
    """A single text chunk derived from a parent PDF page.

    Attributes:
        chunk_id: Unique identifier (UUID4) for this chunk.
        doc_name: Source PDF filename, inherited from the parent page.
        page_number: 1-indexed page number, inherited from the parent page.
        text: The chunk's text content.
        word_count: Number of words in the chunk text.
    """

    chunk_id: str
    doc_name: str
    page_number: int
    text: str
    word_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.word_count = len(self.text.split())

    def to_payload(self) -> dict:
        """Serialise to a flat dict suitable for Qdrant payload storage.

        Returns:
            Dictionary containing all chunk fields for Qdrant metadata.
        """
        return {
            "chunk_id": self.chunk_id,
            "doc_name": self.doc_name,
            "page_number": self.page_number,
            "text": self.text,
            "word_count": self.word_count,
        }


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------


class TextChunker:
    """Splits :class:`~src.pdf_loader.PageDocument` objects into overlapping
    text chunks using a sliding-window strategy on words.

    The chunker tokenises each page's text into words, then slides a window
    of ``chunk_size`` words forward by ``(chunk_size - overlap)`` words at
    each step, creating chunks that share ``overlap`` words with their
    neighbours. This preserves sentence context across chunk boundaries.

    Args:
        chunk_size: Target number of words per chunk. Defaults to 400.
        overlap: Number of words shared between consecutive chunks.
            Defaults to 50. Must be strictly less than ``chunk_size``.

    Raises:
        ValueError: If ``overlap`` >= ``chunk_size``.

    Example:
        >>> chunker = TextChunker(chunk_size=400, overlap=50)
        >>> chunks = chunker.chunk_pages(pages)
        >>> print(chunks[0].doc_name, chunks[0].page_number)
    """

    def __init__(self, chunk_size: int = 400, overlap: int = 50) -> None:
        if overlap >= chunk_size:
            raise ValueError(
                f"overlap ({overlap}) must be less than chunk_size ({chunk_size})."
            )
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.stride = chunk_size - overlap
        logger.info(
            "TextChunker initialized: chunk_size=%d, overlap=%d, stride=%d",
            chunk_size,
            overlap,
            self.stride,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise_whitespace(text: str) -> str:
        """Collapse excessive whitespace and normalise line breaks.

        Args:
            text: Raw text content from a PDF page.

        Returns:
            Cleaned text with normalised whitespace.
        """
        text = re.sub(r"\r\n|\r", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _split_page(self, page: PageDocument) -> List[TextChunk]:
        """Splits a single :class:`PageDocument` into overlapping chunks.

        Args:
            page: A parsed PDF page with text and metadata.

        Returns:
            List of :class:`TextChunk` objects. Returns an empty list if
            the page text is empty after normalisation.
        """
        cleaned = self._normalise_whitespace(page.text)
        if not cleaned:
            logger.debug(
                "Skipping empty page %d of '%s'.",
                page.page_number,
                page.doc_name,
            )
            return []

        words = cleaned.split()
        n_words = len(words)
        chunks: List[TextChunk] = []
        start = 0

        while start < n_words:
            end = min(start + self.chunk_size, n_words)
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            chunks.append(
                TextChunk(
                    chunk_id=str(uuid.uuid4()),
                    doc_name=page.doc_name,
                    page_number=page.page_number,
                    text=chunk_text,
                )
            )

            if end == n_words:
                break
            start += self.stride

        return chunks

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_pages(self, pages: List[PageDocument]) -> List[TextChunk]:
        """Chunks a list of :class:`PageDocument` objects into text chunks.

        Args:
            pages: List of parsed PDF pages from :class:`~src.pdf_loader.PDFLoader`.

        Returns:
            Flat list of :class:`TextChunk` objects across all pages,
            ordered by document name and page number.
        """
        if not pages:
            logger.warning("chunk_pages received an empty page list.")
            return []

        all_chunks: List[TextChunk] = []
        for page in pages:
            page_chunks = self._split_page(page)
            all_chunks.extend(page_chunks)

        logger.info(
            "Chunking complete: %d pages → %d chunks "
            "(chunk_size=%d, overlap=%d).",
            len(pages),
            len(all_chunks),
            self.chunk_size,
            self.overlap,
        )
        return all_chunks
