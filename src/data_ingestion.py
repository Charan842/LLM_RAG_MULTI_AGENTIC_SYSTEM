"""
Module 3: Data Ingestion
------------------------
Loads PDF files, extracts text page-by-page, cleans formatting
artifacts, and preserves page metadata for downstream RAG use.

Usage:
    from src.data_ingestion import load_and_clean_pdf

    pages = load_and_clean_pdf("data/sample_paper.pdf")
    # pages → list of LangChain Document objects
"""

import re
import os
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader


# ── Text cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Normalize raw PDF text:
      1. Fix hyphenated line-breaks  e.g. 'knowl- edge' → 'knowledge'
      2. Collapse newlines into spaces
      3. Collapse repeated whitespace
    """
    if not text:
        return ""
    # Fix hyphenated splits: word- <whitespace> word → wordword
    text = re.sub(r'(\w+)-\s+(\w+)', r'\1\2', text)
    # Newlines → space
    text = re.sub(r'\n+', ' ', text)
    # Multiple spaces → single space
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# ── PDF loader ────────────────────────────────────────────────────────────────

def load_and_clean_pdf(file_path: str) -> List[Document]:
    """
    Load a PDF and return a list of cleaned Document objects.

    Each Document has:
        .page_content  — cleaned text for the page
        .metadata      — {'source': <path>, 'page': <int>}

    Raises:
        FileNotFoundError: if the PDF path does not exist.
        ValueError:        if no text is extracted (e.g. scanned PDF).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {os.path.abspath(file_path)}")

    loader = PyPDFLoader(file_path)
    pages: List[Document] = loader.load()

    if not pages:
        raise ValueError(
            f"No text extracted from '{file_path}'.\n"
            "PDF may be image-based (scanned). Use OCR:\n"
            "  pip install pytesseract pdf2image"
        )

    for page in pages:
        page.page_content = clean_text(page.page_content)

    return pages


# ── Batch loader ──────────────────────────────────────────────────────────────

def load_multiple_pdfs(file_paths: List[str]) -> List[Document]:
    """
    Load and clean multiple PDFs.
    Skips files that fail with a printed warning instead of crashing.

    Returns:
        Flat list of Document objects from all PDFs.
    """
    all_docs: List[Document] = []
    for path in file_paths:
        try:
            docs = load_and_clean_pdf(path)
            all_docs.extend(docs)
            print(f"  Loaded {len(docs)} pages from '{path}'")
        except (FileNotFoundError, ValueError) as e:
            print(f"  WARNING: Skipping '{path}' — {e}")
    return all_docs


# ── Validation helper ─────────────────────────────────────────────────────────

def validate_pages(pages: List[Document]) -> None:
    """Print a per-page summary for quick inspection."""
    print(f"\n{'Page':>4}  {'Chars':>6}  Source")
    print("-" * 50)
    for page in pages:
        pg  = page.metadata.get('page', '?')
        src = os.path.basename(page.metadata.get('source', 'unknown'))
        print(f"{str(pg):>4}  {len(page.page_content):>6}  {src}")
    print(f"\nTotal pages: {len(pages)}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "../data/sample_paper.pdf"

    pages = load_and_clean_pdf(pdf_path)
    validate_pages(pages)

    print("\nSample content (page 0, first 300 chars):")
    print(pages[0].page_content[:300])
