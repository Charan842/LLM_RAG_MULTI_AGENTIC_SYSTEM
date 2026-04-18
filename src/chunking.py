"""
Module 4: Text Chunking
-----------------------
Splits LangChain Document objects into overlapping chunks using
RecursiveCharacterTextSplitter.  Metadata (source, page) is
automatically propagated to every chunk by LangChain.

Usage:
    from src.chunking import chunk_documents

    chunks = chunk_documents(pages)
    # chunks → list of Document objects, each <= chunk_size chars
"""

from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# ── Core function ─────────────────────────────────────────────────────────────

def chunk_documents(
    pages: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """
    Split a list of Document pages into smaller overlapping chunks.

    Args:
        pages:         Output of load_and_clean_pdf() — list of Documents.
        chunk_size:    Maximum characters per chunk (default 1000).
        chunk_overlap: Characters shared between consecutive chunks (default 200).

    Returns:
        List of Document objects with the same metadata as their source pages.

    Raises:
        ValueError: if pages list is empty.
    """
    if not pages:
        raise ValueError("pages list is empty. Load a PDF first.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "],
        length_function=len,
    )

    chunks = splitter.split_documents(pages)
    return chunks


# ── Inspection helper ─────────────────────────────────────────────────────────

def summarise_chunks(chunks: List[Document]) -> None:
    """Print a quick summary of chunk sizes and metadata."""
    if not chunks:
        print("No chunks to summarise.")
        return

    sizes = [len(c.page_content) for c in chunks]
    print(f"Total chunks  : {len(chunks)}")
    print(f"Avg size      : {sum(sizes) // len(sizes)} chars")
    print(f"Min size      : {min(sizes)} chars")
    print(f"Max size      : {max(sizes)} chars")
    print(f"\nSample chunk (index 0):")
    print(f"  Metadata : {chunks[0].metadata}")
    print(f"  Content  : {chunks[0].page_content[:300]}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import os

    # Allow running from the src/ directory or the project root
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.data_ingestion import load_and_clean_pdf

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "../data/sample_paper.pdf"

    pages  = load_and_clean_pdf(pdf_path)
    chunks = chunk_documents(pages)
    summarise_chunks(chunks)
