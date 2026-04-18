"""
Module 6: FAISS Vector Database
---------------------------------
Builds a FAISS in-memory vector store from document chunks and
provides a similarity search retrieval function.

Usage:
    from src.vector_db import build_vector_db, retrieve_context, save_index, load_index

    db      = build_vector_db(chunks, embedding_model)
    context = retrieve_context(db, "What is the methodology?", k=4)
"""

import os
from typing import List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


# ── Build ─────────────────────────────────────────────────────────────────────

def build_vector_db(
    chunks: List[Document],
    embedding_model,
) -> FAISS:
    """
    Embed chunks and build a FAISS index.

    Args:
        chunks:          Output of chunk_documents() — list of Documents.
        embedding_model: Output of get_embedding_model().

    Returns:
        FAISS vector store with all chunks indexed.

    Raises:
        ValueError: if chunks list is empty.
    """
    if not chunks:
        raise ValueError("chunks list is empty. Run chunk_documents() first.")

    db = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model,
    )
    print(f"FAISS index built — {db.index.ntotal} vectors, {db.index.d} dims")
    return db


# ── Retrieve ──────────────────────────────────────────────────────────────────

def retrieve_context(
    vector_db: FAISS,
    query: str,
    k: int = 6,
) -> List[Document]:
    """
    Return the top-k most similar chunks for a given query.

    Args:
        vector_db: FAISS instance from build_vector_db() or load_index().
        query:     Natural language question string.
        k:         Number of chunks to return (default 4).

    Returns:
        List of Document objects ordered by similarity (most similar first).
        Metadata (source, page) is preserved on each Document.

    Raises:
        ValueError: if query is empty.
    """
    if not query.strip():
        raise ValueError("Query string is empty.")

    return vector_db.similarity_search(query=query, k=k)


def retrieve_context_with_scores(
    vector_db: FAISS,
    query: str,
    k: int = 4,
) -> List[Tuple[Document, float]]:
    """
    Same as retrieve_context but also returns L2 distance scores.

    Returns:
        List of (Document, score) tuples.
        Lower score = more similar (cosine distance when embeddings are normalized).
    """
    if not query.strip():
        raise ValueError("Query string is empty.")

    return vector_db.similarity_search_with_score(query=query, k=k)


# ── Persist ───────────────────────────────────────────────────────────────────

def save_index(vector_db: FAISS, path: str = "data/faiss_index") -> None:
    """
    Persist the FAISS index to disk so it can be reloaded without re-embedding.

    Creates two files: <path>/index.faiss and <path>/index.pkl
    """
    os.makedirs(path, exist_ok=True)
    vector_db.save_local(path)
    print(f"Index saved to: {os.path.abspath(path)}")


def load_index(path: str, embedding_model) -> FAISS:
    """
    Reload a saved FAISS index from disk.

    Args:
        path:            Directory previously passed to save_index().
        embedding_model: Must be the same model used when building the index.

    Returns:
        FAISS vector store ready for retrieval.

    Raises:
        FileNotFoundError: if path does not contain a valid index.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved index found at: {os.path.abspath(path)}")

    db = FAISS.load_local(
        path,
        embeddings=embedding_model,
        allow_dangerous_deserialization=True,  # required by LangChain >= 0.1.17
    )
    print(f"Index loaded from '{path}' — {db.index.ntotal} vectors")
    return db


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.data_ingestion import load_and_clean_pdf
    from src.chunking import chunk_documents
    from src.embeddings import get_embedding_model

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "../data/sample_paper.pdf"
    query    = sys.argv[2] if len(sys.argv) > 2 else "What approach is used for liver disease detection?"

    pages   = load_and_clean_pdf(pdf_path)
    chunks  = chunk_documents(pages)
    model   = get_embedding_model()
    db      = build_vector_db(chunks, model)

    save_index(db)

    print(f"\nQuery: {query}\n")
    results = retrieve_context_with_scores(db, query, k=3)
    for i, (doc, score) in enumerate(results):
        print(f"[{i+1}] score={score:.4f} | page={doc.metadata.get('page','?')}")
        print(f"     {doc.page_content[:250]}\n")
