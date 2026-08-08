"""
vector_store.py - Qdrant Vector Database Client, Embedding & Retrieval.

Manages the full lifecycle of a Qdrant collection:
  - Dual-mode init: in-memory fallback or external Qdrant server
  - Embedding generation via sentence-transformers (all-MiniLM-L6-v2)
  - Batch upsert with full metadata payloads
  - Cosine similarity vector search returning top-K results
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any, Dict, List, Optional, Tuple

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer

from src.chunker import TextChunk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COLLECTION_NAME: str = "pdf_rag_collection"
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
VECTOR_SIZE: int = 384
DISTANCE_METRIC = qmodels.Distance.COSINE
DEFAULT_TOP_K: int = 3
BATCH_SIZE: int = 64


# ---------------------------------------------------------------------------
# Data Model
# ---------------------------------------------------------------------------


class SearchResult:
    """Wraps a single Qdrant search hit with convenient attribute access.

    Attributes:
        score: Cosine similarity score in [0, 1].
        chunk_id: Unique chunk identifier from the payload.
        doc_name: Source PDF document name.
        page_number: Source page number (1-indexed).
        text: Retrieved chunk text.
    """

    def __init__(self, score: float, payload: Dict[str, Any]) -> None:
        self.score: float = score
        self.chunk_id: str = payload.get("chunk_id", "")
        self.doc_name: str = payload.get("doc_name", "Unknown")
        self.page_number: int = payload.get("page_number", 0)
        self.text: str = payload.get("text", "")

    def __repr__(self) -> str:
        return (
            f"SearchResult(score={self.score:.4f}, "
            f"doc='{self.doc_name}', page={self.page_number})"
        )


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------


class VectorStore:
    """Manages embedding generation, Qdrant collection lifecycle, and search.

    Attempts to connect to an external Qdrant server using ``QDRANT_URL``
    and ``QDRANT_API_KEY`` environment variables. Falls back gracefully to
    an in-memory Qdrant instance if the external server is unreachable.

    Args:
        qdrant_url: Optional URL of the Qdrant server. Reads ``QDRANT_URL``
            env var if not provided.
        qdrant_api_key: Optional API key for Qdrant Cloud. Reads
            ``QDRANT_API_KEY`` env var if not provided.
        collection_name: Name of the Qdrant collection to use.
        embedding_model: HuggingFace model name for sentence-transformers.

    Example:
        >>> store = VectorStore()
        >>> store.index_chunks(chunks)
        >>> results = store.search("What is RAG?", top_k=3)
    """

    def __init__(
        self,
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
    ) -> None:
        self.collection_name = collection_name
        self._client: Optional[QdrantClient] = None
        self._in_memory: bool = False

        # Resolve connection params from env if not passed directly
        self._qdrant_url = qdrant_url or os.getenv("QDRANT_URL", "")
        self._qdrant_api_key = qdrant_api_key or os.getenv("QDRANT_API_KEY", "")

        logger.info("Loading embedding model: '%s'...", embedding_model)
        self._encoder = SentenceTransformer(embedding_model)
        logger.info("Embedding model loaded (vector dim=%d).", VECTOR_SIZE)

        self._connect()
        self._ensure_collection()

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def _connect(self) -> None:
        """Initialises the Qdrant client.

        Tries an external server first (if ``QDRANT_URL`` is set), then
        falls back to in-memory mode on any connection failure.
        """
        if self._qdrant_url:
            try:
                logger.info(
                    "Connecting to external Qdrant at '%s'...", self._qdrant_url
                )
                kwargs: Dict[str, Any] = {"url": self._qdrant_url, "timeout": 60}
                if self._qdrant_api_key:
                    kwargs["api_key"] = self._qdrant_api_key
                self._client = QdrantClient(**kwargs)
                # Probe the server to verify connectivity
                self._client.get_collections()
                logger.info("Connected to external Qdrant server successfully.")
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Cannot reach external Qdrant ('%s'): %s. "
                    "Falling back to in-memory mode.",
                    self._qdrant_url,
                    exc,
                )

        logger.info("Using Qdrant in-memory mode (data will not persist).")
        self._client = QdrantClient(":memory:")
        self._in_memory = True

    def _ensure_collection(self) -> None:
        """Creates the Qdrant collection if it does not already exist.

        Uses Cosine distance metric with the configured vector dimension.
        Skips creation silently if the collection already exists.
        """
        assert self._client is not None
        existing = {c.name for c in self._client.get_collections().collections}

        if self.collection_name not in existing:
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=VECTOR_SIZE,
                    distance=DISTANCE_METRIC,
                ),
            )
            logger.info(
                "Created Qdrant collection '%s' (dim=%d, metric=Cosine).",
                self.collection_name,
                VECTOR_SIZE,
            )
        else:
            logger.info(
                "Collection '%s' already exists. Skipping creation.",
                self.collection_name,
            )

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generates embeddings for a list of text strings.

        Args:
            texts: List of raw text strings to embed.

        Returns:
            List of embedding vectors (each a list of 384 floats).
        """
        vectors = self._encoder.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=len(texts) > BATCH_SIZE,
            normalize_embeddings=True,
        )
        return vectors.tolist()

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_chunks(self, chunks: List[TextChunk]) -> int:
        """Embeds and upserts a list of :class:`~src.chunker.TextChunk` objects.

        Processes chunks in batches of :data:`BATCH_SIZE` to avoid memory
        spikes when handling large PDF collections.

        Args:
            chunks: List of text chunks to index, each carrying metadata.

        Returns:
            Total number of points successfully upserted into Qdrant.

        Raises:
            RuntimeError: If the Qdrant client is not initialised.
        """
        if not chunks:
            logger.warning("index_chunks called with an empty chunk list.")
            return 0

        assert self._client is not None, "Qdrant client not initialised."

        total_upserted = 0

        for batch_start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[batch_start : batch_start + BATCH_SIZE]
            texts = [c.text for c in batch]

            logger.debug(
                "Embedding batch %d-%d of %d chunks...",
                batch_start + 1,
                batch_start + len(batch),
                len(chunks),
            )
            vectors = self.embed_texts(texts)

            points = [
                qmodels.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload=chunk.to_payload(),
                )
                for chunk, vector in zip(batch, vectors)
            ]

            self._client.upsert(
                collection_name=self.collection_name,
                points=points,
            )
            total_upserted += len(points)

        logger.info(
            "Indexed %d chunk(s) into collection '%s'.",
            total_upserted,
            self.collection_name,
        )
        return total_upserted

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> List[SearchResult]:
        """Performs cosine similarity vector search for a natural-language query.

        Args:
            query: The user's natural-language question.
            top_k: Number of top results to return. Defaults to
                :data:`DEFAULT_TOP_K` (3).

        Returns:
            List of :class:`SearchResult` objects sorted by descending score.

        Raises:
            RuntimeError: If the Qdrant client is not initialised.
        """
        assert self._client is not None, "Qdrant client not initialised."

        logger.debug("Embedding query for search: '%s'", query[:80])
        query_vector = self.embed_texts([query])[0]

        raw_results = self._client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
        )

        results = [
            SearchResult(score=hit.score, payload=hit.payload or {})
            for hit in raw_results
        ]

        logger.info(
            "Search for '%s' returned %d result(s).", query[:60], len(results)
        )
        return results

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @property
    def is_in_memory(self) -> bool:
        """True if using Qdrant in-memory mode (no persistence)."""
        return self._in_memory

    def collection_info(self) -> Dict[str, Any]:
        """Returns basic stats about the current Qdrant collection.

        Returns:
            Dictionary with collection name and vector count.
        """
        assert self._client is not None
        info = self._client.get_collection(self.collection_name)
        return {
            "collection_name": self.collection_name,
            "points_count": getattr(info, "points_count", info.vectors_count),
            "status": str(info.status),
            "in_memory": self._in_memory,
        }
