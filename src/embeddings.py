"""
Module 5: Embeddings Generation
--------------------------------
Initializes a local HuggingFace embedding model and generates
dense vector representations for text chunks.

Model: all-MiniLM-L6-v2
  - 384-dimensional output vectors
  - ~90 MB download on first use (cached automatically)
  - No API key required

Usage:
    from src.embeddings import get_embedding_model, generate_embeddings

    model   = get_embedding_model()
    vectors = generate_embeddings(chunks, model)
"""

from typing import List

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document


# ── Model factory ─────────────────────────────────────────────────────────────

def get_embedding_model(
    model_name: str = "all-MiniLM-L6-v2",
    device: str = "cpu",
    normalize: bool = True,
) -> HuggingFaceEmbeddings:
    """
    Load and return a local HuggingFace embedding model.

    Args:
        model_name: HuggingFace model identifier (default: all-MiniLM-L6-v2).
        device:     'cpu' or 'cuda' (default: 'cpu').
        normalize:  L2-normalize output vectors (default: True).
                    Required for cosine-similarity FAISS search.

    Returns:
        HuggingFaceEmbeddings instance ready for embed_query / embed_documents.

    Note:
        First call downloads ~90 MB to ~/.cache/huggingface.
        Subsequent calls load from disk instantly.
    """
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": normalize},
    )


# ── Batch embedding ───────────────────────────────────────────────────────────

def generate_embeddings(
    chunks: List[Document],
    model: HuggingFaceEmbeddings,
) -> List[List[float]]:
    """
    Embed a list of Document chunks in a single batch call.

    Args:
        chunks: Output of chunk_documents() — list of Document objects.
        model:  Embedding model from get_embedding_model().

    Returns:
        List of float vectors, one per chunk.
        Each vector has 384 dimensions (for all-MiniLM-L6-v2).

    Raises:
        ValueError: if chunks list is empty.
    """
    if not chunks:
        raise ValueError("chunks list is empty. Run chunk_documents() first.")

    texts = [c.page_content for c in chunks]
    return model.embed_documents(texts)


# ── Inspection helper ─────────────────────────────────────────────────────────

def summarise_embeddings(vectors: List[List[float]]) -> None:
    """Print dimension, count, and a sample of the first vector."""
    import math

    if not vectors:
        print("No vectors to summarise.")
        return

    dims  = len(vectors[0])
    count = len(vectors)
    norm  = math.sqrt(sum(v ** 2 for v in vectors[0]))

    print(f"Vectors generated : {count}")
    print(f"Dimensions        : {dims}")
    print(f"L2 norm (vec[0])  : {norm:.6f}  (1.0 = normalized)")
    print(f"Sample values     : {[round(v, 6) for v in vectors[0][:5]]}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import os

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.data_ingestion import load_and_clean_pdf
    from src.chunking import chunk_documents

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "../data/sample_paper.pdf"

    pages   = load_and_clean_pdf(pdf_path)
    chunks  = chunk_documents(pages)
    model   = get_embedding_model()
    vectors = generate_embeddings(chunks, model)

    summarise_embeddings(vectors)
