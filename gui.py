"""
gui.py - DOCAi (Cyberpunk Midnight Neo-Brutalist Web Interface)

Brand Identity: DOCAi
Tagline: GROUNDED DOCUMENT INTELLIGENCE. ZERO HALLUCINATIONS.

Color Scheme: Cyberpunk Midnight Neo-Brutalism
  - Canvas: Deep Obsidian Charcoal (#12131C)
  - Cards & Sidebar: Midnight Slate (#1A1B28)
  - Borders & Primary Accents: Electric Cyan (#00F0FF)
  - Highlights & Secondary Accents: Neon Pink (#FF007F) & Acid Lime (#CCFF00)
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from pathlib import Path
from typing import List, Optional

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.pipeline import RAGPipeline, RAGResponse  # noqa: E402

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="DOCAi — Document Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag.gui")

# ---------------------------------------------------------------------------
# Cyberpunk Midnight Neo-Brutalism CSS
# ---------------------------------------------------------------------------

CYBERPUNK_NEO_CSS = """
<style>
/* ---- Fonts & Global Setup ---- */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700;900&family=JetBrains+Mono:wght@600;700;800&family=Inter:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', 'Inter', -apple-system, sans-serif !important;
    background-color: #12131C !important;
    color: #FFFFFF !important;
}

.stApp {
    background-color: #12131C !important;
}

header[data-testid="stHeader"] {
    background-color: #12131C !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #1A1B28 !important;
    border-right: 3.5px solid #00F0FF !important;
}

[data-testid="stSidebar"] section {
    padding-top: 0.8rem !important;
}

/* Hide default streamlit elements */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* ---- Top Brand Bar ---- */
.docai-brand-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #1A1B28;
    border: 3.5px solid #00F0FF;
    box-shadow: 5px 5px 0px #FF007F;
    padding: 0.85rem 1.25rem;
    margin-bottom: 1.5rem;
}

.docai-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 900;
    font-size: 1.6rem;
    letter-spacing: -0.5px;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    gap: 10px;
}

.docai-badge {
    background: #FF007F;
    color: #FFFFFF;
    border: 2px solid #FFFFFF;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 800;
    padding: 3px 10px;
    box-shadow: 2px 2px 0px #00F0FF;
    text-transform: uppercase;
}

.docai-status-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    font-weight: 800;
    background: #CCFF00;
    border: 2px solid #000000;
    color: #000000;
    padding: 4px 10px;
    box-shadow: 2.5px 2.5px 0px #00F0FF;
}

/* ---- Neo-Brutalist Buttons ---- */
div.stButton > button {
    background-color: #1A1B28 !important;
    color: #FFFFFF !important;
    border: 3.5px solid #00F0FF !important;
    box-shadow: 4px 4px 0px #FF007F !important;
    border-radius: 0px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 800 !important;
    font-size: 0.92rem !important;
    padding: 0.6rem 1rem !important;
    transition: all 0.1s ease-in-out !important;
}

div.stButton > button:hover {
    background-color: #00F0FF !important;
    color: #000000 !important;
    transform: translate(-2px, -2px) !important;
    box-shadow: 6px 6px 0px #CCFF00 !important;
}

div.stButton > button:active {
    transform: translate(2px, 2px) !important;
    box-shadow: 2px 2px 0px #FF007F !important;
}

/* New Chat Button (Sidebar) */
div.stButton > button[key="new_chat_btn"] {
    background-color: #FF007F !important;
    color: #FFFFFF !important;
    box-shadow: 4px 4px 0px #00F0FF !important;
    border: 3.5px solid #FFFFFF !important;
}

div.stButton > button[key="new_chat_btn"]:hover {
    background-color: #00F0FF !important;
    color: #000000 !important;
    box-shadow: 6px 6px 0px #CCFF00 !important;
}

/* Chat History Items */
div.stButton > button[key^="conv_btn_"] {
    background-color: #1A1B28 !important;
    border: 2.5px solid #333448 !important;
    box-shadow: 3px 3px 0px #00F0FF !important;
    text-align: left !important;
    font-size: 0.85rem !important;
    font-weight: 700 !important;
    color: #FFFFFF !important;
}

div.stButton > button[key^="conv_btn_active_"] {
    background-color: #CCFF00 !important;
    border: 2.5px solid #000000 !important;
    box-shadow: 4px 4px 0px #FF007F !important;
    color: #000000 !important;
}

/* Delete Button */
div.stButton > button[key^="del_btn_"] {
    background-color: #FF007F !important;
    color: #FFFFFF !important;
    border: 2px solid #FFFFFF !important;
    box-shadow: 2px 2px 0px #00F0FF !important;
    padding: 0.3rem !important;
}

/* ---- Welcome / Landing Hero ---- */
.docai-hero-box {
    background: #1A1B28;
    border: 4px solid #00F0FF;
    box-shadow: 7px 7px 0px #FF007F;
    padding: 2.5rem 2rem;
    text-align: center;
    margin: 1.5rem 0 2rem 0;
}

.docai-hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.5rem;
    font-weight: 900;
    color: #FFFFFF;
    text-transform: uppercase;
    letter-spacing: -1px;
    margin-bottom: 0.5rem;
}

.docai-hero-tagline {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.9rem;
    font-weight: 800;
    background: #CCFF00;
    display: inline-block;
    padding: 4px 12px;
    border: 2.5px solid #000000;
    box-shadow: 3px 3px 0px #00F0FF;
    color: #000000;
}

/* ---- Skeleton Shimmer Animation ---- */
@keyframes neo-shimmer {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

.neo-skeleton-container {
    background: #1A1B28;
    border: 3.5px solid #00F0FF;
    box-shadow: 5px 5px 0px #FF007F;
    padding: 1.25rem;
    margin: 0.5rem 0 1rem 0;
}

.neo-skeleton-line {
    background: linear-gradient(90deg, #1A1B28 25%, #00F0FF 50%, #1A1B28 75%);
    background-size: 200% 100%;
    animation: neo-shimmer 1.5s infinite;
    border: 1.5px solid #00F0FF;
    height: 18px;
    margin-bottom: 10px;
}

.neo-skeleton-title { width: 50%; height: 24px; margin-bottom: 14px; background: linear-gradient(90deg, #1A1B28 25%, #FF007F 50%, #1A1B28 75%); background-size: 200% 100%; }
.neo-skeleton-w90 { width: 90%; }
.neo-skeleton-w75 { width: 75%; }
.neo-skeleton-w60 { width: 60%; }

/* Prompt Card Buttons */
div.stButton > button[key^="card_"] {
    background: #1A1B28 !important;
    border: 3.5px solid #00F0FF !important;
    box-shadow: 5px 5px 0px #FF007F !important;
    padding: 1.25rem !important;
    text-align: left !important;
    font-size: 0.9rem !important;
    font-weight: 700 !important;
    color: #FFFFFF !important;
    min-height: 90px !important;
    height: 100% !important;
    line-height: 1.4 !important;
}

div.stButton > button[key^="card_"]:hover {
    background: #00F0FF !important;
    color: #000000 !important;
    transform: translate(-3px, -3px) !important;
    box-shadow: 8px 8px 0px #CCFF00 !important;
}

/* ---- Chat Message Boxes ---- */
[data-testid="stChatMessage"] {
    background-color: #1A1B28 !important;
    border: 3.5px solid #00F0FF !important;
    box-shadow: 5px 5px 0px #FF007F !important;
    border-radius: 0px !important;
    padding: 1.25rem !important;
    margin-bottom: 1.25rem !important;
    color: #FFFFFF !important;
}

/* User avatar */
[data-testid="stChatMessage"] [data-testid="stAvatar"] {
    background-color: #FF007F !important;
    border: 2px solid #FFFFFF !important;
    color: #FFFFFF !important;
    font-weight: bold !important;
}

/* ---- Citation Chips & Cards ---- */
.docai-chip {
    display: inline-flex;
    align-items: center;
    background: #CCFF00;
    color: #000000;
    border: 2px solid #000000;
    box-shadow: 2px 2px 0px #00F0FF;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 800;
    font-size: 0.78rem;
    padding: 3px 8px;
    margin-right: 6px;
    margin-top: 6px;
}

.docai-citation-card {
    background: #12131C;
    border: 2.5px solid #00F0FF;
    box-shadow: 4px 4px 0px #FF007F;
    padding: 0.85rem 1.1rem;
    margin: 0.6rem 0;
}

.docai-citation-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 800;
    color: #00F0FF;
    font-size: 0.88rem;
    margin-bottom: 0.3rem;
}

.docai-citation-text {
    font-family: 'Inter', sans-serif;
    color: #E2E8F0;
    font-style: italic;
    font-size: 0.84rem;
    line-height: 1.5;
}

/* ---- Chat Input Bar ---- */
[data-testid="stChatInput"] {
    background-color: #1A1B28 !important;
    border: 3.5px solid #00F0FF !important;
    box-shadow: 6px 6px 0px #FF007F !important;
    border-radius: 0px !important;
}

[data-testid="stChatInput"] textarea {
    color: #FFFFFF !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #8E8E93 !important;
}
</style>
"""

# ---------------------------------------------------------------------------
# Caching Architecture for High-Speed Loading
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def _get_cached_pipeline(data_dir: str = "./data") -> RAGPipeline:
    """Caches heavy RAGPipeline (embedding models + Qdrant connection) in memory."""
    return RAGPipeline(data_dir=data_dir)


@st.cache_data(show_spinner=False)
def _cached_query(_pipeline: RAGPipeline, question: str) -> RAGResponse:
    """Caches vector retrieval and LLM response for identical queries."""
    return _pipeline.query(question)


# ---------------------------------------------------------------------------
# State Management & Instant Auto-Load
# ---------------------------------------------------------------------------

def _init_session_state() -> None:
    """Initialises multi-conversation chat state and cached vector pipeline instantly."""
    if "conversations" not in st.session_state:
        st.session_state.conversations = {}

    if "active_conv_id" not in st.session_state or not st.session_state.conversations:
        initial_id = f"chat_{int(time.time())}"
        st.session_state.conversations[initial_id] = {
            "id": initial_id,
            "title": "New Session",
            "messages": [],
        }
        st.session_state.active_conv_id = initial_id

    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    if "pipeline" not in st.session_state or st.session_state.pipeline is None:
        try:
            pipeline = _get_cached_pipeline(data_dir="./data")
            st.session_state.pipeline = pipeline
            st.session_state.ingested = True
            info = pipeline.get_collection_info()
            st.session_state.vector_count = info.get("points_count") or info.get("vectors_count") or 0
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not auto-load pipeline on launch: %s", exc)
            st.session_state.pipeline = None
            st.session_state.ingested = False
            st.session_state.vector_count = 0


def _get_active_conversation() -> dict:
    """Gets current active conversation object."""
    active_id = st.session_state.active_conv_id
    if active_id not in st.session_state.conversations:
        if st.session_state.conversations:
            st.session_state.active_conv_id = list(st.session_state.conversations.keys())[0]
        else:
            new_id = f"chat_{int(time.time())}"
            st.session_state.conversations[new_id] = {
                "id": new_id,
                "title": "New Session",
                "messages": [],
            }
            st.session_state.active_conv_id = new_id
    return st.session_state.conversations[st.session_state.active_conv_id]


# ---------------------------------------------------------------------------
# Sidebar (DOCAi Navigation & History)
# ---------------------------------------------------------------------------

def render_sidebar() -> tuple:
    """Renders DOCAi sidebar with chat history and document manager."""
    with st.sidebar:
        # Header / Branding (No logo or tagline)
        st.markdown(
            """
            <div style="background:#12131C; color:#FFFFFF; padding:0.8rem 1rem; border:3.5px solid #00F0FF; box-shadow:4px 4px 0px #FF007F; margin-bottom:1.2rem;">
                <div style="font-family:'Space Grotesk', sans-serif; font-weight:900; font-size:1.5rem; letter-spacing:-0.5px;">
                    DOCAi
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # New Chat Button
        if st.button("➕  NEW CHAT SESSION", key="new_chat_btn", use_container_width=True):
            new_id = f"chat_{int(time.time())}"
            st.session_state.conversations[new_id] = {
                "id": new_id,
                "title": "New Session",
                "messages": [],
            }
            st.session_state.active_conv_id = new_id
            st.session_state.pending_prompt = None
            st.rerun()

        # Chat History List
        st.markdown(
            "<div style='font-family:\"JetBrains Mono\", monospace; font-size:0.75rem; color:#00F0FF; font-weight:800; text-transform:uppercase; margin: 1.2rem 0 0.5rem 0;'>📜 RECENT SESSIONS</div>",
            unsafe_allow_html=True,
        )

        convs = list(st.session_state.conversations.values())
        convs.reverse()  # Latest on top

        for conv in convs:
            c_id = conv["id"]
            is_active = (c_id == st.session_state.active_conv_id)
            title = conv["title"]

            col_title, col_del = st.columns([5, 1])

            with col_title:
                btn_key = f"conv_btn_active_{c_id}" if is_active else f"conv_btn_{c_id}"
                display_title = f"💬 {title[:18]}..." if len(title) > 18 else f"💬 {title}"
                if st.button(display_title, key=btn_key, use_container_width=True):
                    st.session_state.active_conv_id = c_id
                    st.rerun()

            with col_del:
                if st.button("✖", key=f"del_btn_{c_id}", help="Delete Session"):
                    del st.session_state.conversations[c_id]
                    if st.session_state.active_conv_id == c_id:
                        st.session_state.active_conv_id = None
                    st.rerun()

        st.markdown("<div style='margin: 1.2rem 0; border-bottom: 3.5px solid #00F0FF;'></div>", unsafe_allow_html=True)

        # Vector Engine Status Pill
        vec_count = getattr(st.session_state, "vector_count", 0)
        status_bg = "#CCFF00" if vec_count > 0 else "#FF007F"
        status_text = f"{vec_count:,} VECTORS" if vec_count > 0 else "EMPTY INDEX"

        st.markdown(
            f"""
            <div style="background:#12131C; border:3.5px solid #00F0FF; box-shadow:4px 4px 0px #FF007F; padding:0.65rem 0.85rem; margin-bottom:1rem;">
                <div style="font-family:'JetBrains Mono', monospace; font-size:0.7rem; font-weight:800; text-transform:uppercase; color:#FFFFFF;">QDRANT STATUS</div>
                <div style="display:inline-block; background:{status_bg}; border:2px solid #000000; padding:2px 8px; font-family:'JetBrains Mono', monospace; font-size:0.8rem; font-weight:800; color:#000000; margin-top:4px;">
                    {status_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Document Manager Section
        with st.expander("📁 PDF DOCUMENT MANAGER", expanded=False):
            uploaded_files = st.file_uploader(
                "Upload PDFs",
                type=["pdf"],
                accept_multiple_files=True,
            )

            chunk_size = st.number_input("Chunk Size", 100, 1000, 400, 50)
            overlap = st.number_input("Overlap", 0, 200, 50, 10)
            top_k = st.number_input("Top-K Retrieved", 1, 10, 3, 1)

            if uploaded_files and st.button("⚡ INDEX FILES", use_container_width=True):
                with st.spinner("Indexing PDFs..."):
                    temp_dir = Path(tempfile.mkdtemp())
                    for uf in uploaded_files:
                        dest = temp_dir / uf.name
                        dest.write_bytes(uf.getbuffer())

                    pipeline = RAGPipeline(
                        data_dir=str(temp_dir),
                        chunk_size=chunk_size,
                        chunk_overlap=overlap,
                        top_k=top_k,
                    )
                    n_chunks = pipeline.ingest()
                    st.session_state.pipeline = pipeline
                    st.session_state.ingested = True
                    info = pipeline.get_collection_info()
                    st.session_state.vector_count = info.get("points_count") or info.get("vectors_count") or 0

                    if n_chunks == 0:
                        st.info("Documents were up-to-date!")
                    else:
                        st.success(f"Indexed {n_chunks} new chunks!")
                    time.sleep(1)
                    st.rerun()

        # List of existing PDFs in data directory
        data_path = Path("./data")
        if data_path.exists():
            pdfs = list(data_path.glob("*.pdf"))
            if pdfs:
                with st.expander(f"📚 DATASET ({len(pdfs)} PDFs)", expanded=False):
                    for pdf in pdfs:
                        st.markdown(
                            f"<div style='font-family:\"JetBrains Mono\", monospace; font-size:0.75rem; font-weight:700; color:#00F0FF; padding:2px 0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;'>• {pdf.name}</div>",
                            unsafe_allow_html=True,
                        )

    return chunk_size, overlap, top_k


# ---------------------------------------------------------------------------
# DOCAi Top Bar
# ---------------------------------------------------------------------------

def render_header() -> None:
    """Renders DOCAi Top Brand Bar."""
    st.markdown(
        """
        <div class="docai-brand-bar">
            <div class="docai-title">
                <span>DOCAi</span>
                <span class="docai-badge">RAG</span>
            </div>
            <div class="docai-status-tag">
                MODEL: GEMMA-4 (OPENROUTER)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# DOCAi Hero Screen
# ---------------------------------------------------------------------------

def render_welcome_screen() -> None:
    """Renders DOCAi landing view with prompt cards."""
    st.markdown(
        """
        <div class="docai-hero-box">
            <div class="docai-hero-title">GROUNDED DOCUMENT INTELLIGENCE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "⚖️  RIGHT TO PRIVACY DECISION\nWhat is the main conclusion of the Puttaswamy case regarding fundamental privacy?",
            key="card_1",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = "What is the main conclusion of the Puttaswamy case regarding fundamental privacy?"
            st.rerun()

        if st.button(
            "📜  INSOLVENCY & CREDITORS\nSummarize the key rulings on Committee of Creditors in the Essar Steel judgment.",
            key="card_2",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = "Summarize the key rulings on Committee of Creditors in the Essar Steel judgment."
            st.rerun()

    with col2:
        if st.button(
            "👥  LEGAL CASE PARTIES\nWhere does the name Mukherjee appear across the loaded legal documents?",
            key="card_3",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = "Where does the name Mukherjee appear across the loaded legal documents?"
            st.rerun()

        if st.button(
            "📊  DATASET OVERVIEW\nWhat are the primary constitutional topics covered in the loaded PDF library?",
            key="card_4",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = "What are the primary constitutional topics covered in the loaded PDF library?"
            st.rerun()


# ---------------------------------------------------------------------------
# Message Response Renderer
# ---------------------------------------------------------------------------

def render_assistant_response(response: RAGResponse) -> None:
    """Renders assistant reply with source chips."""
    st.markdown(response.answer)

    if response.citations:
        chips_html = "".join(
            f'<span class="docai-chip">[{i}] {c.doc_name[:22]}... (p.{c.page_number})</span>'
            for i, c in enumerate(response.citations, start=1)
        )
        st.markdown(f"<div style='margin-top: 1rem;'>{chips_html}</div>", unsafe_allow_html=True)

        st.markdown(
            f"<div style='font-family:\"JetBrains Mono\", monospace; font-size:0.78rem; font-weight:800; "
            f"color:#CCFF00; text-transform:uppercase; margin:1rem 0 0.5rem 0;'>📚 VERIFIED SOURCES ({len(response.citations)})</div>",
            unsafe_allow_html=True,
        )
        for i, c in enumerate(response.citations, start=1):
            st.markdown(
                f"""
                <div class="docai-citation-card">
                    <div class="docai-citation-title">[{i}] {c.doc_name} — Page {c.page_number} &nbsp;|&nbsp; Relevance: {c.score:.3f}</div>
                    <div class="docai-citation-text">"{c.snippet}"</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Main App Loop
# ---------------------------------------------------------------------------

def main() -> None:
    """Main Entry Point."""
    st.markdown(CYBERPUNK_NEO_CSS, unsafe_allow_html=True)
    _init_session_state()

    render_sidebar()
    render_header()

    active_conv = _get_active_conversation()
    messages = active_conv["messages"]

    if not messages:
        render_welcome_screen()

    # Render Messages
    for msg in messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(f"**{msg['content']}**")
            else:
                render_assistant_response(msg["response"])

    # Input Box
    user_prompt = st.chat_input("ASK ANYTHING ABOUT YOUR PDF DOCUMENTS...")

    if st.session_state.pending_prompt:
        user_prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_prompt:
        if active_conv["title"] == "New Session":
            active_conv["title"] = user_prompt[:22] + ("..." if len(user_prompt) > 22 else "")

        messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(f"**{user_prompt}**")

        with st.chat_message("assistant"):
            if st.session_state.pipeline is None:
                st.error("Pipeline not initialised. Check data folder or Qdrant connection.")
            else:
                pipeline: RAGPipeline = st.session_state.pipeline
                with st.spinner("Searching vectors & generating answer..."):
                    response = _cached_query(pipeline, user_prompt)

                render_assistant_response(response)
                messages.append({"role": "assistant", "response": response})


if __name__ == "__main__":
    main()
