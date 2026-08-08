# 📚 DOCAi — PDF RAG Assistant

A production-ready, modular **Retrieval-Augmented Generation (RAG)** application built in Python 3.11+ that ingests PDF documents, indexes vectors into Qdrant, and generates grounded answers strictly using OpenRouter free models — complete with exact page-level citations.

---

## 🏗️ Architecture

```
┌─────────────┐    ┌──────────────┐    ┌──────────────────────┐
│  PDF Files  │───▶│  PDFLoader   │───▶│  TextChunker         │
│  (data/)    │    │  Page-level  │    │  Sliding window      │
│             │    │  metadata    │    │  400 words / 50 ovlp │
└─────────────┘    └──────────────┘    └──────────┬───────────┘
                                                  │ TextChunk[]
                                                  ▼
                                       ┌──────────────────────┐
                                       │  VectorStore         │
                                       │  sentence-transformers│
                                       │  all-MiniLM-L6-v2   │
                                       │  Qdrant (Cosine)     │
                                       └──────────┬───────────┘
                                                  │
                          ┌────────────┐          │ top-K chunks
                          │  User      │──────────▶
                          │  Question  │          ▼
                          └────────────┘ ┌──────────────────────┐
                                         │  LLMClient           │
                                         │  OpenRouter API      │
                                         │  gemma-4-31b-it:free │
                                         │  (strict grounding)  │
                                         └──────────┬───────────┘
                                                    │
                                                    ▼
                                         ┌──────────────────────┐
                                         │  RAGResponse         │
                                         │  Answer + Citations  │
                                         │  (doc, page, score)  │
                                         └──────────┬───────────┘
```

---

## 🛠️ Technology Stack & Libraries

| Component        | Library / Service                     | Purpose |
|-----------------|---------------------------------------|---------|
| **Language**     | Python 3.11+                          | Core application logic |
| **PDF Parsing**   | `pypdf`                               | Page-by-page text & metadata extraction |
| **Embeddings**    | `sentence-transformers`               | `all-MiniLM-L6-v2` (384-dim, local CPU execution) |
| **Vector DB**     | `qdrant-client`                       | Qdrant Cloud Free Tier / Docker or `:memory:` fallback |
| **LLM Gateway**   | OpenRouter API                        | `google/gemma-4-31b-it:free` (Fallback: `openrouter/free`) |
| **HTTP Client**   | `httpx`                               | Resilient API calls with exponential backoff |
| **CLI & Web UI**  | `argparse` + `streamlit`              | Dual interfaces (CLI & Neo-Brutalist Web GUI) |

---

## 🎯 Assumptions & Key Design Decisions

1. **Strict Hallucination Guardrail**: The system prompt forces the LLM to rely strictly on retrieved context. If context is insufficient, it returns `"The requested information is not available in the supplied documents."`
2. **Page-Level Citation Lineage**: Every chunk tracks its parent `doc_name` and 1-indexed `page_number`, providing exact, verifiable citations.
3. **Smart Ingestion Caching**: The pipeline uses `.ingested_state.json` to hash document timestamps. Unmodified files are instantly skipped on consecutive runs.
4. **Vector Store Fallback**: Automatically connects to Qdrant Cloud via `QDRANT_URL` and `QDRANT_API_KEY`. If unconfigured, gracefully falls back to local in-memory storage (`:memory:`).

---

## 🚀 How to Run the Application

### 1. Prerequisites & Virtual Environment
```bash
python -m venv .venv
# Activate on Windows:
.venv\Scripts\activate
# Activate on Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)
Create a `.env` file in the root directory:
```env
OPENROUTER_API_KEY=sk-or-v1-your-openrouter-key
QDRANT_URL=https://your-qdrant-cluster-url
QDRANT_API_KEY=your-qdrant-api-key
```

### 3. Run Web GUI (Streamlit)
```bash
streamlit run gui.py
```
Open `http://localhost:8501` to use the interactive application with multi-chat history and document upload.

### 4. Run CLI Interface
```bash
# Interactive mode:
python app.py

# Single-shot query mode:
python app.py --query "What is the main conclusion of the Puttaswamy case?"
```

### 5. Run Automated Test Suite
```bash
pytest tests/ -v
```

---

## Project Structure

```
rag-app/
├── data/                   # Drop PDFs here
├── src/
│   ├── pdf_loader.py       # PDF parsing + page metadata
│   ├── chunker.py          # Sliding-window chunker
│   ├── vector_store.py     # Qdrant lifecycle + search
│   ├── llm_client.py       # OpenRouter client + retries
│   └── pipeline.py         # Orchestration layer
├── app.py                  # CLI entrypoint
├── gui.py                  # Streamlit web UI
├── tests/test_rag.py       # pytest suite
├── requirements.txt
└── .env.example
```

---

## Key Design Decisions

### Chunking Strategy
- **Algorithm**: Sliding window over tokenised word list
- **Chunk size**: 400 words (∼300–400 tokens) — balances context richness vs. retrieval precision
- **Overlap**: 50 words — prevents answer truncation at chunk boundaries
- **Metadata lineage**: Every chunk carries `doc_name` + `page_number` from its parent page, enabling exact citations

### Embedding Model
- **Model**: `all-MiniLM-L6-v2` (22M parameters, 384 dimensions)
- **Reasons**: Fast on CPU, strong semantic quality, Apache-2.0 license, widely benchmarked
- **Normalisation**: L2-normalised vectors → cosine similarity = dot product

### Guardrails
- System prompt strictly instructs the LLM to use **only** the provided context blocks
- Standard fallback message: *"The requested information is not available in the supplied documents."*
- Temperature set to `0.1` for deterministic, factual output

### Resilience
- Exponential backoff (up to 3 retries) on API failures
- Model fallback: `gemini-2.0-flash-exp:free` → `llama-3.3-70b-instruct:free`
- Qdrant fallback: external server → in-memory
