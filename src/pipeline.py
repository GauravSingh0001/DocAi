"""
pipeline.py - RAG Orchestration Layer.

Ties together all RAG components:
  1. PDF loading (PDFLoader)
  2. Text chunking (TextChunker)
  3. Vector indexing & retrieval (VectorStore)
  4. Answer generation (LLMClient)

Exposes a high-level RAGPipeline class with simple ingest() and query() methods.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional

from src.chunker import TextChunker
from src.llm_client import LLMClient, NOT_FOUND_RESPONSE
from src.pdf_loader import PDFLoader
from src.vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class Citation:
    """Represents a single source citation for a generated answer.

    Attributes:
        doc_name: Name of the source PDF document.
        page_number: 1-indexed page number within the PDF.
        snippet: Short text excerpt from the retrieved chunk (first 300 chars).
        score: Cosine similarity score of the retrieved chunk.
    """

    doc_name: str
    page_number: int
    snippet: str
    score: float

    def __str__(self) -> str:
        return (
            f"  📄 {self.doc_name} — Page {self.page_number} "
            f"(score: {self.score:.3f})\n"
            f"     \"{self.snippet[:250]}...\""
        )


@dataclass
class RAGResponse:
    """The complete response from a RAG pipeline query.

    Attributes:
        question: The original user question.
        answer: The generated answer (grounded in retrieved context).
        citations: List of source citations used to generate the answer.
        is_grounded: True if the answer was derived from context (not the
            fallback not-found message).
    """

    question: str
    answer: str
    citations: List[Citation] = field(default_factory=list)
    is_grounded: bool = True

    def format_citations(self) -> str:
        """Returns a formatted string of all citations.

        Returns:
            Multi-line citation block, or a "no citations" message.
        """
        if not self.citations:
            return "  (No citations — answer not grounded in documents)"
        return "\n".join(str(c) for c in self.citations)


# ---------------------------------------------------------------------------
# RAG Pipeline
# ---------------------------------------------------------------------------


class RAGPipeline:
    """End-to-end RAG orchestrator combining loading, indexing, and generation.

    Manages the full pipeline lifecycle:
    - **Ingestion**: Load PDFs → chunk → embed → index in Qdrant
    - **Querying**: Embed query → retrieve top-K chunks → generate answer

    Args:
        data_dir: Directory containing PDF files to ingest.
        chunk_size: Target word count per text chunk.
        chunk_overlap: Word overlap between consecutive chunks.
        top_k: Number of top retrieved chunks to pass to the LLM.
        openrouter_api_key: Optional API key override (reads env var by default).
        qdrant_url: Optional Qdrant server URL override.
        qdrant_api_key: Optional Qdrant API key override.

    Example:
        >>> pipeline = RAGPipeline(data_dir="./data")
        >>> pipeline.ingest()
        >>> response = pipeline.query("What is the main topic?")
        >>> print(response.answer)
    """

    def __init__(
        self,
        data_dir: str = "./data",
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        top_k: int = 3,
        openrouter_api_key: Optional[str] = None,
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
    ) -> None:
        self.data_dir = data_dir
        self.top_k = top_k
        self._ingested: bool = False

        logger.info("Initialising RAGPipeline components...")

        self._loader = PDFLoader(data_dir=data_dir)
        self._chunker = TextChunker(chunk_size=chunk_size, overlap=chunk_overlap)
        self._vector_store = VectorStore(
            qdrant_url=qdrant_url,
            qdrant_api_key=qdrant_api_key,
        )
        self._llm = LLMClient(api_key=openrouter_api_key)

        mode = "in-memory" if self._vector_store.is_in_memory else "external"
        logger.info("RAGPipeline ready. Qdrant mode: %s.", mode)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, data_dir: Optional[str] = None) -> int:
        """Loads, chunks, and indexes all PDFs from the data directory.

        This method is idempotent for the same files but will add duplicate
        vectors if called multiple times without clearing the collection.

        Args:
            data_dir: Optional directory path override. Uses the instance's
                ``data_dir`` if not provided.

        Returns:
            Total number of chunks indexed into Qdrant.

        Raises:
            FileNotFoundError: If the data directory does not exist.
        """
        import json
        from pathlib import Path

        target_dir_path = Path(data_dir or self.data_dir).resolve()
        logger.info("Starting ingestion from: '%s'", target_dir_path)

        state_file = target_dir_path / ".ingested_state.json"
        ingested_state = {}
        if state_file.exists():
            try:
                ingested_state = json.loads(state_file.read_text())
            except json.JSONDecodeError:
                logger.warning("Corrupted state file found. Starting fresh.")

        pdf_files = list(target_dir_path.glob("*.pdf"))
        files_to_ingest = []
        new_state = {}

        for pdf in pdf_files:
            mtime = pdf.stat().st_mtime
            new_state[pdf.name] = mtime
            if ingested_state.get(pdf.name) != mtime:
                files_to_ingest.append(pdf)

        if not files_to_ingest:
            logger.info("All documents are up-to-date. Skipping ingestion.")
            self._ingested = True
            return 0

        logger.info("Found %d new/modified PDF(s) out of %d to ingest.", len(files_to_ingest), len(pdf_files))

        pages = self._loader.load_files(files_to_ingest)
        if not pages:
            logger.warning(
                "No pages loaded from new files in '%s'.", target_dir_path
            )
            return 0

        chunks = self._chunker.chunk_pages(pages)
        if not chunks:
            logger.warning("No chunks generated. PDFs may contain no extractable text.")
            return 0

        count = self._vector_store.index_chunks(chunks)
        self._ingested = True

        state_file.write_text(json.dumps(new_state, indent=2))

        info = self._vector_store.collection_info()
        logger.info(
            "Ingestion complete. Chunks indexed: %d | Collection size: %s vectors.",
            count,
            info.get("vectors_count", "N/A"),
        )
        return count

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(self, question: str) -> RAGResponse:
        """Retrieves relevant context and generates a grounded answer.

        Args:
            question: A natural-language question about the ingested documents.

        Returns:
            A :class:`RAGResponse` containing the answer and citations.

        Raises:
            RuntimeError: If :meth:`ingest` has not been called and the
                collection is empty.
        """
        if not question or not question.strip():
            return RAGResponse(
                question=question,
                answer="Please provide a valid question.",
                citations=[],
                is_grounded=False,
            )

        logger.info("Processing query: '%s'", question[:80])

        # --- Step 1: Vector search ---
        results: List[SearchResult] = self._vector_store.search(
            query=question, top_k=self.top_k
        )

        if not results:
            logger.warning("No results found in vector store for query.")
            return RAGResponse(
                question=question,
                answer=NOT_FOUND_RESPONSE,
                citations=[],
                is_grounded=False,
            )

        # --- Step 2: Build context & citations ---
        context_texts = [r.text for r in results]
        citations = [
            Citation(
                doc_name=r.doc_name,
                page_number=r.page_number,
                snippet=r.text[:300],
                score=r.score,
            )
            for r in results
        ]

        # --- Step 3: LLM generation ---
        answer = self._llm.generate(question=question, context_texts=context_texts)

        is_grounded = answer != NOT_FOUND_RESPONSE

        logger.info(
            "Query complete. Grounded: %s | Citations: %d.",
            is_grounded,
            len(citations),
        )

        return RAGResponse(
            question=question,
            answer=answer,
            citations=citations if is_grounded else [],
            is_grounded=is_grounded,
        )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_collection_info(self) -> dict:
        """Returns metadata about the current Qdrant collection.

        Returns:
            Dictionary with collection stats.
        """
        return self._vector_store.collection_info()
