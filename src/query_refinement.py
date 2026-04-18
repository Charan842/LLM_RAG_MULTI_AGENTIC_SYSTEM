"""
Module 7: Query Refinement Layer
----------------------------------
Uses Ollama (llama3:latest) to rewrite vague user queries into
specific, academic, retrieval-friendly queries before FAISS search.

Usage:
    from src.query_refinement import get_llm, refine_query, refined_retrieve

    llm     = get_llm()
    refined = refine_query(llm, "How does this work?")
    docs    = refined_retrieve(llm, vector_db, "How does this work?", k=4)
"""

from typing import List, Tuple

from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
from langchain_core.documents import Document


# ── Prompt ────────────────────────────────────────────────────────────────────

_REFINEMENT_TEMPLATE = """You are an academic research assistant.
Rewrite the following query to make it more specific, technical, and suitable for retrieving relevant sections from a research paper.

Focus on: methodology, model, dataset, approach, techniques.

Rules:
- Return ONLY the refined query, nothing else.
- Do not add explanations or bullet points.
- Keep it one sentence.

Original Query: {user_query}
Refined Query:"""

_prompt = PromptTemplate(
    input_variables=["user_query"],
    template=_REFINEMENT_TEMPLATE,
)


# ── LLM factory ───────────────────────────────────────────────────────────────

def get_llm(
    model: str = "llama3:latest",
    base_url: str = "http://localhost:11434",
    temperature: float = 0,
) -> OllamaLLM:
    """
    Return an Ollama LLM instance for query refinement.

    Args:
        model:       Ollama model name (default: llama3:latest).
        base_url:    Ollama server URL (default: http://localhost:11434).
        temperature: Sampling temperature — 0 for deterministic output.

    Returns:
        OllamaLLM instance.

    Note:
        Raises ConnectionError at invoke time if Ollama is not running.
        Start Ollama with: ollama serve
    """
    return OllamaLLM(
        model=model,
        base_url=base_url,
        temperature=temperature,
    )


# ── Core function ─────────────────────────────────────────────────────────────

def refine_query(llm: OllamaLLM, user_query: str) -> str:
    """
    Rewrite a vague user query into an academic, retrieval-friendly query.

    Args:
        llm:        OllamaLLM instance from get_llm().
        user_query: Raw natural language question from the user.

    Returns:
        Refined query string (single sentence, no extra text).

    Raises:
        ValueError: if user_query is empty.
    """
    if not user_query.strip():
        raise ValueError("user_query is empty.")

    prompt  = _prompt.format(user_query=user_query)
    refined = llm.invoke(prompt)
    return refined.strip()


# ── Integration helper ────────────────────────────────────────────────────────

def refined_retrieve(
    llm: OllamaLLM,
    vector_db,
    user_query: str,
    k: int = 4,
) -> Tuple[str, List[Document]]:
    """
    Refine the query then retrieve top-k chunks — drop-in for retrieve_context.

    Args:
        llm:        OllamaLLM instance.
        vector_db:  FAISS instance from build_vector_db() or load_index().
        user_query: Raw user question.
        k:          Number of chunks to return (default 4).

    Returns:
        (refined_query, docs) tuple so callers can log what was actually searched.
    """
    refined = refine_query(llm, user_query)
    docs    = vector_db.similarity_search(query=refined, k=k)
    return refined, docs


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import os

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.data_ingestion import load_and_clean_pdf
    from src.chunking import chunk_documents
    from src.embeddings import get_embedding_model
    from src.vector_db import build_vector_db

    pdf_path   = sys.argv[1] if len(sys.argv) > 1 else "../data/sample_paper.pdf"
    user_query = sys.argv[2] if len(sys.argv) > 2 else "What method did they use?"

    pages     = load_and_clean_pdf(pdf_path)
    chunks    = chunk_documents(pages)
    emb_model = get_embedding_model()
    db        = build_vector_db(chunks, emb_model)
    llm       = get_llm()

    refined, docs = refined_retrieve(llm, db, user_query, k=3)

    print(f"Original : {user_query}")
    print(f"Refined  : {refined}")
    print(f"Chunks   : {len(docs)}\n")
    for i, doc in enumerate(docs):
        print(f"[{i+1}] page={doc.metadata.get('page','?')}")
        print(f"     {doc.page_content[:250]}\n")
