"""
RAG Application - Core Source Package.

This package contains the modular components for the PDF Retrieval-Augmented
Generation (RAG) system:
  - pdf_loader: PDF parsing and page-level metadata extraction
  - chunker: Sliding-window text chunking with metadata lineage
  - vector_store: Qdrant client, embedding, and vector search
  - llm_client: OpenRouter API client with retries
  - pipeline: Orchestration layer combining retrieval and generation
"""
