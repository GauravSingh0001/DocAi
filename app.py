"""
app.py - Interactive Command-Line Interface for the PDF RAG Application.

Usage:
    python app.py [--data-dir PATH] [--top-k N] [--chunk-size N] [--overlap N]

Supports two operating modes:
  1. Interactive REPL: Ask questions in a continuous loop.
  2. Single-shot: Pass --query "your question" for non-interactive use.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import textwrap
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Bootstrap: load .env before importing any src modules
# ---------------------------------------------------------------------------
load_dotenv()

from src.pipeline import RAGPipeline, RAGResponse  # noqa: E402

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("rag.cli")


# ---------------------------------------------------------------------------
# ANSI Colour Helpers
# ---------------------------------------------------------------------------

class Colour:
    """Simple ANSI colour codes for terminal formatting."""
    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    CYAN   = "\033[96m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    DIM    = "\033[2m"

    @staticmethod
    def supports_colour() -> bool:
        """Returns True if the terminal supports ANSI codes."""
        return sys.stdout.isatty() and os.name != "nt" or os.environ.get("FORCE_COLOR")


def _c(text: str, code: str) -> str:
    """Wrap text with ANSI colour code if the terminal supports it."""
    if Colour.supports_colour():
        return f"{code}{text}{Colour.RESET}"
    return text


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

BANNER = r"""
██████╗  ██████╗  ██████╗ █████╗ ██╗
██╔══██╗██╔═══██╗██╔════╝██╔══██╗██║
██║  ██║██║   ██║██║     ███████║██║
██║  ██║██║   ██║██║     ██╔══██║██║
██████╔╝╚██████╔╝╚██████╗██║  ██║██║
╚═════╝  ╚═════╝  ╚═════╝╚═╝  ╚═╝╚═╝
"""

DIVIDER = "─" * 60


def print_banner() -> None:
    """Prints the startup banner to stdout."""
    print(_c(BANNER, Colour.CYAN))


def print_response(response: RAGResponse) -> None:
    """Pretty-prints a :class:`~src.pipeline.RAGResponse` to the terminal.

    Args:
        response: The RAG pipeline response to display.
    """
    print()
    print(_c(DIVIDER, Colour.DIM))
    print(_c("🤖  ANSWER", Colour.BOLD))
    print()

    wrapped = textwrap.fill(response.answer, width=72, initial_indent="  ", subsequent_indent="  ")
    if response.is_grounded:
        print(_c(wrapped, Colour.GREEN))
    else:
        print(_c(wrapped, Colour.YELLOW))

    if response.citations:
        print()
        print(_c("📎  SOURCES", Colour.BOLD))
        for i, citation in enumerate(response.citations, start=1):
            print()
            print(
                _c(
                    f"  [{i}] {citation.doc_name}  —  Page {citation.page_number}"
                    f"  (score: {citation.score:.3f})",
                    Colour.CYAN,
                )
            )
            snippet = textwrap.fill(
                f'"{citation.snippet[:240]}…"',
                width=68,
                initial_indent="      ",
                subsequent_indent="      ",
            )
            print(_c(snippet, Colour.DIM))

    print()
    print(_c(DIVIDER, Colour.DIM))


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Constructs the CLI argument parser.

    Returns:
        Configured :class:`argparse.ArgumentParser` instance.
    """
    parser = argparse.ArgumentParser(
        prog="rag-cli",
        description="Interactive PDF RAG Assistant — ask questions about your PDFs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python app.py
              python app.py --data-dir ./my_pdfs --top-k 5
              python app.py --query "What is the executive summary?"
        """),
    )
    parser.add_argument(
        "--data-dir",
        default="./data",
        help="Directory containing PDF files to ingest (default: ./data).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top retrieved chunks to pass to the LLM (default: 3).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=400,
        help="Word count per chunk (default: 400).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=50,
        help="Word overlap between consecutive chunks (default: 50).",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Single question for non-interactive (batch) mode.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging for all modules.",
    )
    return parser


# ---------------------------------------------------------------------------
# Main Entry Points
# ---------------------------------------------------------------------------

def run_interactive(pipeline: RAGPipeline) -> None:
    """Runs the interactive REPL query loop.

    Args:
        pipeline: An ingested :class:`~src.pipeline.RAGPipeline` instance.
    """
    print()
    print(_c("✅  Documents indexed. Ready for questions.", Colour.GREEN))
    print(_c("   Type 'quit', 'exit', or press Ctrl+C to stop.\n", Colour.DIM))

    while True:
        try:
            question = input(_c("❓  Your question: ", Colour.BOLD)).strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n" + _c("Goodbye! 👋", Colour.CYAN))
            break

        if not question:
            print(_c("  ⚠  Please enter a question.", Colour.YELLOW))
            continue

        if question.lower() in {"quit", "exit", "q"}:
            print(_c("Goodbye! 👋", Colour.CYAN))
            break

        response = pipeline.query(question)
        print_response(response)


def main() -> int:
    """Main CLI entry point.

    Returns:
        Exit code: 0 for success, 1 for errors.
    """
    parser = build_parser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    print_banner()

    # ------------------------------------------------------------------
    # Validate data directory
    # ------------------------------------------------------------------
    data_dir = Path(args.data_dir).resolve()
    if not data_dir.exists():
        print(
            _c(
                f"✗  Data directory not found: {data_dir}\n"
                "   Please create it and place PDF files inside.",
                Colour.RED,
            )
        )
        return 1

    pdf_count = len(list(data_dir.glob("*.pdf")))
    print(
        _c(f"📂  Data directory: {data_dir}", Colour.DIM)
        + f"  ({pdf_count} PDF file(s) found)"
    )

    if pdf_count == 0:
        print(_c("⚠   No PDF files found. Please add PDFs to the data directory.", Colour.YELLOW))
        return 1

    # ------------------------------------------------------------------
    # Initialise pipeline
    # ------------------------------------------------------------------
    print(_c("\n⏳  Initialising pipeline (loading models)...\n", Colour.DIM))

    try:
        pipeline = RAGPipeline(
            data_dir=str(data_dir),
            chunk_size=args.chunk_size,
            chunk_overlap=args.overlap,
            top_k=args.top_k,
        )
    except ValueError as exc:
        print(_c(f"✗  Configuration error: {exc}", Colour.RED))
        return 1

    # ------------------------------------------------------------------
    # Ingest documents
    # ------------------------------------------------------------------
    print(_c("⏳  Ingesting PDF documents...\n", Colour.DIM))

    try:
        n_chunks = pipeline.ingest()
    except Exception as exc:  # noqa: BLE001
        print(_c(f"✗  Ingestion failed: {exc}", Colour.RED))
        return 1

    info = pipeline.get_collection_info()
    
    if n_chunks == 0:
        points = info.get("points_count") or info.get("vectors_count") or 0
        if points > 0:
            print(_c(f"✅  Using existing Qdrant collection ({points} vectors).", Colour.GREEN))
        else:
            print(_c("⚠   No content indexed. Check if PDFs contain extractable text.", Colour.YELLOW))
            return 1
    else:
        print(
            _c(
                f"✅  Indexed {n_chunks} chunks into Qdrant "
                f"({'in-memory' if info.get('in_memory') else 'external'} mode).",
                Colour.GREEN,
            )
        )

    # ------------------------------------------------------------------
    # Single-shot or interactive mode
    # ------------------------------------------------------------------
    if args.query:
        response = pipeline.query(args.query)
        print_response(response)
        return 0

    run_interactive(pipeline)
    return 0


if __name__ == "__main__":
    sys.exit(main())
