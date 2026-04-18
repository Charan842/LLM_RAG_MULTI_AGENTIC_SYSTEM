"""
Module 7: Model Context Protocol (MCP Layer) — Dynamic Version
--------------------------------------------------------------
Converts retrieved Document chunks into a TASK-AWARE structured context
block and assembles an adaptive LLM prompt based on query intent.

Key upgrades over static MCP:
  - classify_query()  → detects query intent from keywords
  - build_context()   → filters chunks relevant to query type
  - build_prompt()    → adds query-type-specific instruction

Backward compatible: query_type defaults to "general" so all existing
callers (agents.py) continue to work without changes to their signatures.

Usage:
    from mcp import classify_query, build_context, build_prompt

    query_type = classify_query(user_query)
    context    = build_context(docs, query_type)
    prompt     = build_prompt(context, user_query, query_type)
    answer     = llm.invoke(prompt)
"""

from typing import List

from langchain_core.documents import Document


# ── Query type → filter keywords mapping ─────────────────────────────────────

_QUERY_KEYWORDS = {
    "method": {
        "classify": ["method", "approach", "model", "algorithm",
                     "technique", "architecture", "framework", "detection"],
        "filter":   ["method", "approach", "model", "algorithm",
                     "technique", "architecture", "framework", "proposed"],
    },
    "data": {
        "classify": ["dataset", "data", "preprocessing", "features",
                     "training", "samples", "collection", "input"],
        "filter":   ["dataset", "data", "features", "preprocessing",
                     "samples", "training", "collection"],
    },
    "comparison": {
        "classify": ["compare", "comparison", "difference", "versus",
                     "vs", "better", "advantage", "outperform"],
        "filter":   [],   # empty → keep ALL chunks
    },
    "general": {
        "classify": [],
        "filter":   [],   # empty → keep ALL chunks
    },
}

# ── Query type classifier ─────────────────────────────────────────────────────

def classify_query(query: str) -> str:
    """
    Classify a user query into one of four intent types using keyword matching.

    Types:
        "method"     → questions about methodology / approach / model
        "data"       → questions about dataset / preprocessing / features
        "comparison" → questions comparing approaches or results
        "general"    → everything else (default)

    Args:
        query: Raw user question string.

    Returns:
        One of: "method", "data", "comparison", "general"
    """
    q = query.lower()
    for query_type, cfg in _QUERY_KEYWORDS.items():
        if query_type == "general":
            continue    # checked last as fallback
        if any(kw in q for kw in cfg["classify"]):
            return query_type
    return "general"


# ── Adaptive context builder ──────────────────────────────────────────────────

def build_context(docs: List[Document], query_type: str = "general") -> str:
    """
    Format retrieved Document objects into a structured <RETRIEVED_CONTEXT>
    block, filtering chunks by query-type relevance.

    Filtering behaviour:
        "method"     → keep chunks that contain method/approach/model keywords
        "data"       → keep chunks that contain data/dataset/features keywords
        "comparison" → keep ALL chunks
        "general"    → keep ALL chunks

    Safety fallback: if filtering removes every chunk, all chunks are included
    so the LLM always has something to work with.

    Args:
        docs:       Output of retrieve_context() — list of Document objects.
        query_type: Output of classify_query(). Defaults to "general".

    Returns:
        A structured string enclosed in <RETRIEVED_CONTEXT> tags.

    Raises:
        ValueError: if docs list is empty.
    """
    if not docs:
        raise ValueError(
            "docs list is empty. Run retrieve_context() before build_context()."
        )

    filter_keywords = _QUERY_KEYWORDS.get(query_type, {}).get("filter", [])

    # Apply keyword filter only when the type has specific filter words
    if filter_keywords:
        filtered_docs = [
            doc for doc in docs
            if any(kw in doc.page_content.lower() for kw in filter_keywords)
        ]
        # Safety fallback: if nothing matched, use all docs
        if not filtered_docs:
            print(f"[MCP] No chunks matched filter for type '{query_type}' — using all chunks")
            filtered_docs = docs
    else:
        filtered_docs = docs   # comparison / general → no filtering

    print(f"[MCP] Query Type     : {query_type}")
    print(f"[MCP] Filtered chunks: {len(filtered_docs)} / {len(docs)}")

    sections = []
    for doc in filtered_docs:
        page = doc.metadata.get("page", "N/A")
        text = doc.page_content.strip()
        sections.append(f"[Source: Page {page}]\n{text}")

    body = "\n\n".join(sections)
    return f"<RETRIEVED_CONTEXT>\n\n{body}\n\n</RETRIEVED_CONTEXT>"


# ── Adaptive prompt builder ───────────────────────────────────────────────────

_FOCUS_INSTRUCTIONS = {
    "method":     "Focus on explaining the methodology, approach, or model described.",
    "data":       "Focus on the dataset used, preprocessing steps, and input features.",
    "comparison": "Compare the approaches or results clearly using the context.",
    "general":    "Answer clearly and concisely using the context.",
}

_PROMPT_TEMPLATE = """\
You are an AI research assistant.

Use ONLY the provided context. Do NOT add new information.
If the answer is not found, say:
"I could not find this information in the document."

Instruction: {focus}

Context:
{context}

Question:
{query}

Answer:"""


def build_prompt(context: str, query: str, query_type: str = "general") -> str:
    """
    Assemble the final LLM prompt with a query-type-specific focus instruction.

    Args:
        context:    Output of build_context() — the <RETRIEVED_CONTEXT> block.
        query:      The ORIGINAL user question (not the refined query).
        query_type: Output of classify_query(). Defaults to "general".

    Returns:
        Complete prompt string ready to pass to llm.invoke().

    Raises:
        ValueError: if context or query is empty.
    """
    if not context.strip():
        raise ValueError("context is empty. Run build_context() first.")
    if not query.strip():
        raise ValueError("query is empty.")

    focus = _FOCUS_INSTRUCTIONS.get(query_type, _FOCUS_INSTRUCTIONS["general"])
    return _PROMPT_TEMPLATE.format(focus=focus, context=context, query=query)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import os

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from data_ingestion import load_and_clean_pdf
    from chunking import chunk_documents
    from embeddings import get_embedding_model
    from vector_db import build_vector_db, retrieve_context
    from query_refinement import get_llm, refine_query

    pdf_path   = sys.argv[1] if len(sys.argv) > 1 else "../data/sample_paper.pdf"
    user_query = sys.argv[2] if len(sys.argv) > 2 else "What method is used for liver disease detection?"

    pages     = load_and_clean_pdf(pdf_path)
    chunks    = chunk_documents(pages)
    emb_model = get_embedding_model()
    db        = build_vector_db(chunks, emb_model)
    llm       = get_llm()

    query_type = classify_query(user_query)
    refined    = refine_query(llm, user_query)
    docs       = retrieve_context(db, refined, k=6)
    context    = build_context(docs, query_type)
    prompt     = build_prompt(context, user_query, query_type)
    answer     = llm.invoke(prompt)

    print(f"Original query : {user_query}")
    print(f"Query type     : {query_type}")
    print(f"Refined query  : {refined}")
    print(f"\n{context}")
    print(f"\nFinal answer:\n{answer}")
