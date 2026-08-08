"""
tests/test_rag.py - Basic pytest suite for the PDF RAG Application.

Tests cover:
  - PDFLoader: empty-directory behavior, single-file extraction
  - TextChunker: chunking logic, metadata lineage, overlap
  - VectorStore: in-memory init, indexing, search
  - LLMClient: missing API key validation
  - RAGPipeline: end-to-end smoke test with a synthetic document
"""

from __future__ import annotations

import os
import tempfile
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _dummy_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensures a dummy OPENROUTER_API_KEY is always set for tests."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-00000000")


@pytest.fixture()
def empty_data_dir(tmp_path: Path) -> Path:
    """Returns a temporary empty directory (no PDFs)."""
    return tmp_path


@pytest.fixture()
def sample_pdf_path(tmp_path: Path) -> Path:
    """Creates a minimal, valid PDF file using reportlab (if available).

    Falls back to a pre-encoded single-page PDF binary if reportlab is absent.
    """
    pdf_path = tmp_path / "sample.pdf"

    try:
        from reportlab.lib.pagesizes import A4  # type: ignore
        from reportlab.pdfgen import canvas  # type: ignore

        c = canvas.Canvas(str(pdf_path), pagesize=A4)
        c.setFont("Helvetica", 12)
        c.drawString(72, 750, "Retrieval-Augmented Generation (RAG) Overview")
        c.drawString(72, 730, "RAG combines dense retrieval with large language models.")
        c.drawString(72, 710, "Documents are chunked, embedded, and stored in a vector DB.")
        c.save()
    except ImportError:
        # Minimal valid 1-page PDF (generated offline)
        _MINIMAL_PDF = (
            b"%PDF-1.4\n"
            b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
            b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
            b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R"
            b"/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
            b"4 0 obj<</Length 44>>\nstream\nBT /F1 12 Tf 72 720 Td"
            b" (RAG test document.) Tj ET\nendstream\nendobj\n"
            b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
            b"xref\n0 6\n0000000000 65535 f \n"
            b"0000000009 00000 n \n0000000058 00000 n \n"
            b"0000000115 00000 n \n0000000266 00000 n \n"
            b"0000000360 00000 n \n"
            b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n441\n%%EOF\n"
        )
        pdf_path.write_bytes(_MINIMAL_PDF)

    return pdf_path


# ---------------------------------------------------------------------------
# PDFLoader Tests
# ---------------------------------------------------------------------------


class TestPDFLoader:
    """Tests for :class:`~src.pdf_loader.PDFLoader`."""

    def test_load_all_empty_dir_returns_empty_list(self, empty_data_dir: Path) -> None:
        """load_all() should return [] and not raise when no PDFs exist."""
        from src.pdf_loader import PDFLoader

        loader = PDFLoader(data_dir=str(empty_data_dir))
        pages = loader.load_all()
        assert pages == [], "Expected empty list for directory with no PDFs."

    def test_load_file_nonexistent_raises(self, tmp_path: Path) -> None:
        """load_file() must raise FileNotFoundError for missing files."""
        from src.pdf_loader import PDFLoader

        loader = PDFLoader()
        with pytest.raises(FileNotFoundError):
            loader.load_file(str(tmp_path / "ghost.pdf"))

    def test_load_all_missing_dir_raises(self) -> None:
        """load_all() must raise FileNotFoundError for a non-existent directory."""
        from src.pdf_loader import PDFLoader

        loader = PDFLoader(data_dir="/nonexistent/path/xyz_999")
        with pytest.raises(FileNotFoundError):
            loader.load_all()

    def test_load_file_returns_page_documents(self, sample_pdf_path: Path) -> None:
        """load_file() should return non-empty list with correct metadata."""
        from src.pdf_loader import PDFLoader, PageDocument

        loader = PDFLoader()
        pages = loader.load_file(str(sample_pdf_path))

        assert len(pages) >= 1
        page = pages[0]
        assert isinstance(page, PageDocument)
        assert page.doc_name == sample_pdf_path.name
        assert page.page_number == 1
        assert isinstance(page.text, str)

    def test_page_numbers_are_sequential(self, sample_pdf_path: Path) -> None:
        """Page numbers must start at 1 and be sequential."""
        from src.pdf_loader import PDFLoader

        loader = PDFLoader()
        pages = loader.load_file(str(sample_pdf_path))
        for i, page in enumerate(pages, start=1):
            assert page.page_number == i

    def test_load_all_batches_multiple_pdfs(self, tmp_path: Path, sample_pdf_path: Path) -> None:
        """load_all() should aggregate pages from multiple PDFs."""
        import shutil
        from src.pdf_loader import PDFLoader

        # Copy the sample PDF twice under different names
        shutil.copy(sample_pdf_path, tmp_path / "doc_a.pdf")
        shutil.copy(sample_pdf_path, tmp_path / "doc_b.pdf")

        loader = PDFLoader(data_dir=str(tmp_path))
        pages = loader.load_all()

        doc_names = {p.doc_name for p in pages}
        assert "doc_a.pdf" in doc_names
        assert "doc_b.pdf" in doc_names


# ---------------------------------------------------------------------------
# TextChunker Tests
# ---------------------------------------------------------------------------


class TestTextChunker:
    """Tests for :class:`~src.chunker.TextChunker`."""

    def test_invalid_overlap_raises(self) -> None:
        """Overlap >= chunk_size must raise ValueError."""
        from src.chunker import TextChunker

        with pytest.raises(ValueError):
            TextChunker(chunk_size=100, overlap=100)

    def test_empty_pages_returns_empty(self) -> None:
        """chunk_pages([]) must return an empty list."""
        from src.chunker import TextChunker

        chunker = TextChunker()
        assert chunker.chunk_pages([]) == []

    def test_metadata_inherited_from_page(self, sample_pdf_path: Path) -> None:
        """Each chunk must inherit doc_name and page_number from its parent page."""
        from src.chunker import TextChunker
        from src.pdf_loader import PDFLoader

        pages = PDFLoader().load_file(str(sample_pdf_path))
        chunks = TextChunker(chunk_size=10, overlap=2).chunk_pages(pages)

        if chunks:
            for chunk in chunks:
                assert chunk.doc_name == pages[0].doc_name
                assert chunk.page_number >= 1

    def test_chunk_size_respected(self) -> None:
        """No chunk should exceed chunk_size words by more than the overlap."""
        from src.chunker import TextChunker
        from src.pdf_loader import PageDocument

        long_text = " ".join([f"word{i}" for i in range(1000)])
        page = PageDocument(doc_name="test.pdf", page_number=1, text=long_text)

        chunk_size = 100
        overlap = 20
        chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)
        chunks = chunker.chunk_pages([page])

        for chunk in chunks:
            assert chunk.word_count <= chunk_size

    def test_overlap_creates_shared_words(self) -> None:
        """Consecutive chunks must share ~overlap words."""
        from src.chunker import TextChunker
        from src.pdf_loader import PageDocument

        # 50 distinct words
        words = [f"w{i:03d}" for i in range(50)]
        text = " ".join(words)
        page = PageDocument(doc_name="test.pdf", page_number=1, text=text)

        chunk_size = 20
        overlap = 5
        chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)
        chunks = chunker.chunk_pages([page])

        assert len(chunks) >= 2, "Expected at least 2 chunks for overlap test."

        w0 = set(chunks[0].text.split())
        w1 = set(chunks[1].text.split())
        shared = w0 & w1
        assert len(shared) >= overlap - 1, (
            f"Expected ~{overlap} shared words, got {len(shared)}."
        )

    def test_each_chunk_has_unique_id(self) -> None:
        """All chunk_ids must be unique UUIDs."""
        from src.chunker import TextChunker
        from src.pdf_loader import PageDocument

        text = " ".join([f"word{i}" for i in range(500)])
        page = PageDocument(doc_name="test.pdf", page_number=1, text=text)

        chunks = TextChunker(chunk_size=50, overlap=5).chunk_pages([page])
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Duplicate chunk IDs detected."


# ---------------------------------------------------------------------------
# VectorStore Tests
# ---------------------------------------------------------------------------


class TestVectorStore:
    """Tests for :class:`~src.vector_store.VectorStore` (in-memory mode)."""

    @pytest.fixture(autouse=True)
    def _force_in_memory(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Remove QDRANT_URL so tests always use in-memory mode."""
        monkeypatch.delenv("QDRANT_URL", raising=False)

    def test_initialises_in_memory(self) -> None:
        """VectorStore must default to in-memory mode without QDRANT_URL."""
        from src.vector_store import VectorStore

        store = VectorStore()
        assert store.is_in_memory

    def test_collection_created(self) -> None:
        """The Qdrant collection must exist after initialisation."""
        from src.vector_store import VectorStore, COLLECTION_NAME

        store = VectorStore()
        info = store.collection_info()
        assert info["collection_name"] == COLLECTION_NAME

    def test_index_and_search(self) -> None:
        """Indexed chunks must be retrievable via vector search."""
        from src.chunker import TextChunk
        from src.vector_store import VectorStore

        store = VectorStore()
        chunks = [
            TextChunk(
                chunk_id="chunk-001",
                doc_name="guide.pdf",
                page_number=1,
                text="Retrieval-Augmented Generation combines retrieval with LLMs.",
            ),
            TextChunk(
                chunk_id="chunk-002",
                doc_name="guide.pdf",
                page_number=2,
                text="Python is a versatile programming language used in AI.",
            ),
        ]

        n = store.index_chunks(chunks)
        assert n == 2

        results = store.search("What is RAG?", top_k=2)
        assert len(results) >= 1
        # The RAG-related chunk should rank first
        assert "retrieval" in results[0].text.lower() or "rag" in results[0].text.lower()

    def test_search_returns_metadata(self) -> None:
        """Search results must include doc_name and page_number payloads."""
        from src.chunker import TextChunk
        from src.vector_store import VectorStore

        store = VectorStore()
        chunk = TextChunk(
            chunk_id="c-meta",
            doc_name="meta_test.pdf",
            page_number=7,
            text="The transformer architecture introduced the attention mechanism.",
        )
        store.index_chunks([chunk])
        results = store.search("attention mechanism")

        assert results[0].doc_name == "meta_test.pdf"
        assert results[0].page_number == 7

    def test_empty_index_returns_no_results(self) -> None:
        """Searching an empty collection must return an empty list."""
        from src.vector_store import VectorStore

        store = VectorStore()
        results = store.search("anything")
        assert results == []


# ---------------------------------------------------------------------------
# LLMClient Tests
# ---------------------------------------------------------------------------


class TestLLMClient:
    """Tests for :class:`~src.llm_client.LLMClient`."""

    def test_missing_api_key_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """LLMClient must raise ValueError when no API key is available."""
        from src.llm_client import LLMClient

        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(ValueError, match="API key"):
            LLMClient(api_key=None)

    def test_empty_context_returns_not_found(self) -> None:
        """generate() with no context must return the canonical not-found message."""
        from src.llm_client import LLMClient, NOT_FOUND_RESPONSE

        client = LLMClient(api_key="dummy-key")
        result = client.generate(question="What is AI?", context_texts=[])
        assert result == NOT_FOUND_RESPONSE

    @patch("src.llm_client.httpx.Client")
    def test_generate_returns_mocked_answer(self, mock_httpx: MagicMock) -> None:
        """generate() must return the LLM's content field from a mocked response."""
        from src.llm_client import LLMClient

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "RAG stands for Retrieval-Augmented Generation."}}]
        }
        mock_response.raise_for_status = MagicMock()

        mock_client_instance = MagicMock()
        mock_client_instance.__enter__ = MagicMock(return_value=mock_client_instance)
        mock_client_instance.__exit__ = MagicMock(return_value=False)
        mock_client_instance.post.return_value = mock_response
        mock_httpx.return_value = mock_client_instance

        client = LLMClient(api_key="dummy-key")
        answer = client.generate(
            question="What is RAG?",
            context_texts=["RAG is Retrieval-Augmented Generation."],
        )
        assert "RAG" in answer


# ---------------------------------------------------------------------------
# RAGPipeline Integration Tests
# ---------------------------------------------------------------------------


class TestRAGPipeline:
    """Integration smoke tests for :class:`~src.pipeline.RAGPipeline`."""

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("QDRANT_URL", raising=False)

    def test_ingest_empty_dir_returns_zero(self, empty_data_dir: Path) -> None:
        """ingest() must return 0 for an empty data directory."""
        from src.pipeline import RAGPipeline

        pipeline = RAGPipeline(
            data_dir=str(empty_data_dir),
            openrouter_api_key="dummy-key",
        )
        n = pipeline.ingest()
        assert n == 0

    def test_query_without_ingestion_returns_not_found(
        self, empty_data_dir: Path
    ) -> None:
        """Querying an empty collection must return a not-found response."""
        from src.llm_client import NOT_FOUND_RESPONSE
        from src.pipeline import RAGPipeline

        pipeline = RAGPipeline(
            data_dir=str(empty_data_dir),
            openrouter_api_key="dummy-key",
        )
        response = pipeline.query("What is AI?")
        assert response.answer == NOT_FOUND_RESPONSE
        assert not response.is_grounded

    @patch("src.llm_client.httpx.Client")
    def test_full_pipeline_smoke(
        self,
        mock_httpx: MagicMock,
        sample_pdf_path: Path,
        tmp_path: Path,
    ) -> None:
        """End-to-end: ingest → query should return a non-empty answer."""
        import shutil
        from src.pipeline import RAGPipeline
    
        data_dir = tmp_path / "pipeline_data"
        data_dir.mkdir()
        shutil.copy(sample_pdf_path, data_dir / sample_pdf_path.name)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "This is a grounded test answer."}}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_client_instance = MagicMock()
        mock_client_instance.__enter__ = MagicMock(return_value=mock_client_instance)
        mock_client_instance.__exit__ = MagicMock(return_value=False)
        mock_client_instance.post.return_value = mock_response
        mock_httpx.return_value = mock_client_instance

        pipeline = RAGPipeline(
            data_dir=str(data_dir),
            openrouter_api_key="dummy-key",
            chunk_size=50,
            chunk_overlap=5,
        )
        n_chunks = pipeline.ingest()
        assert n_chunks > 0, "Expected at least one chunk to be indexed."

        response = pipeline.query("What is in the document?")
        assert response.answer == "This is a grounded test answer."
        assert response.is_grounded
