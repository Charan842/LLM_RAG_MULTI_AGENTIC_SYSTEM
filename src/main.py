"""
RAG System — Full Integration Pipeline
----------------------------------------
Wires every module into a single callable pipeline:

  User Query
      ↓
  agent_pipeline  (agents.py — phi3, 8 agents)
      ↙ internally runs:
      Refiner → Retriever → Context Builder → Reader
      → Analyzer → Reviewer → Critic → Explainer
      ↓
  Final Answer

Run:
    cd src
    python main.py

Or with a custom query:
    python main.py "Explain the dataset used in the paper."
"""

import os
import sys

# ── Make src-relative imports work whether run from project root or src/ ──────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from data_ingestion import load_and_clean_pdf
from chunking import chunk_documents
from embeddings import get_embedding_model
from vector_db import build_vector_db, save_index
from agents import get_agent_llm, agent_pipeline
from mcp import classify_query


# ── Orchestration ────────────────────────────────────────────────────────────

def route_agents(query_type: str) -> list:
    """
    Return the ordered agent flow for a given query type.

    Flows:
        "method"     → skip Analyzer (method info extracted by Reader directly)
        "data"       → include Analyzer (dataset/feature extraction needed)
        "comparison" → full pipeline (all agents)
        "general"    → minimal pipeline (no Analyzer, no Reviewer/Critic overhead)

    Args:
        query_type: Output of classify_query() — one of method/data/comparison/general.

    Returns:
        Ordered list of agent name strings for agent_pipeline(flow=...).
    """
    flows = {
        "method":     ["refiner", "retriever", "context_builder",
                       "reader", "reviewer", "critic", "explainer"],
        "data":       ["refiner", "retriever", "context_builder",
                       "reader", "analyzer", "reviewer", "critic", "explainer"],
        "comparison": ["refiner", "retriever", "context_builder",
                       "reader", "analyzer", "reviewer", "critic", "explainer"],
        "general":    ["refiner", "retriever", "context_builder",
                       "reader", "explainer"],
    }
    flow = flows.get(query_type, flows["general"])
    print(f"[ORCHESTRATOR] query_type={query_type!r} → flow: {' → '.join(flow)}")
    return flow


# ── Config ────────────────────────────────────────────────────────────────────

PDF_PATH        = os.path.join(_HERE, "..", "data", "sample_paper.pdf")
FAISS_PATH      = os.path.join(_HERE, "..", "data", "faiss_index")
RETRIEVAL_K     = 6
AGENT_MODEL     = "phi3"
OLLAMA_BASE_URL = "http://localhost:11434"


# ── One-time setup (called once per process) ──────────────────────────────────

def build_pipeline():
    """
    Load PDF, chunk, embed, and build FAISS index.
    Returns (vector_db, emb_model) ready for repeated queries.
    """
    print("[1/4] Loading and cleaning PDF ...")
    pages = load_and_clean_pdf(PDF_PATH)
    print(f"      Pages loaded: {len(pages)}")

    print("[2/4] Chunking documents ...")
    chunks = chunk_documents(pages)
    print(f"      Chunks created: {len(chunks)}")

    print("[3/4] Loading embedding model ...")
    emb_model = get_embedding_model()

    print("[4/4] Building FAISS index ...")
    db = build_vector_db(chunks, emb_model)
    save_index(db, FAISS_PATH)

    return db, emb_model


# ── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(answer: str, context: str) -> dict:
    """
    Soft groundedness check: passes if ANY of the first 6 meaningful words
    of the answer appear in the context.

    Uses 'any' instead of 'all' to tolerate LLM rephrasing while still
    catching completely hallucinated answers whose vocabulary shares nothing
    with the retrieved context.
    """
    if not answer or not context:
        return {"grounded": True}

    context_lower = context.lower()
    # Strip punctuation before comparing so "context." matches "context"
    important_words = [
        w.strip(".,;:!?") for w in answer.lower().split()
        if len(w.strip(".,;:!?")) > 3
    ][:6]

    if not important_words:
        return {"grounded": True}   # trivial / very short answer — treat as safe

    grounded = any(w in context_lower for w in important_words)
    return {"grounded": grounded}


# ── Per-query pipeline ────────────────────────────────────────────────────────

def run_pipeline(query: str, vector_db=None, emb_model=None) -> str:
    """
    Execute the full RAG pipeline for a single user query.

    Args:
        query:      Raw natural language question from the user.
        vector_db:  Pre-built FAISS index (built once via build_pipeline).
        emb_model:  Embedding model (reused across queries).

    Returns:
        Final plain-language answer string from the Explainer agent.
    """
    if vector_db is None or emb_model is None:
        vector_db, emb_model = build_pipeline()

    print(f"\n{'='*55}")
    print(f"Original query : {query}")
    print(f"{'='*55}\n")

    # ── Classify and route ────────────────────────────────────────────────────
    query_type = classify_query(query)
    flow       = route_agents(query_type)

    structured_memory = {"method": None, "model": None, "dataset": None, "task": None}

    # ── Centralized state ─────────────────────────────────────────────────────
    state = {
        "query":             query,
        "refined_query":     None,
        "docs":              None,
        "context":           None,
        "reader_output":     None,
        "analysis":          None,
        "structured_fields": None,
        "verified_answer":   None,
        "critique":          None,
        "final_answer":      None,
        "query_type":        query_type,
        "structured_memory": structured_memory,
        "logs":              [],
        "k":                 RETRIEVAL_K,
    }

    llm    = get_agent_llm(model=AGENT_MODEL, base_url=OLLAMA_BASE_URL)
    result = agent_pipeline(
        query, vector_db, llm,
        k=RETRIEVAL_K,
        structured_memory=structured_memory,
        flow=flow,
        state=state,
    )

    # Observability logging
    sm = result.get("structured_memory", {})
    print(f"\nQuery type      : {result.get('query_type', 'general')}")
    print(f"Flow selected   : {' → '.join(result.get('flow', []))}")
    print(f"Refined query   : {result['refined_query']}")
    print(f"Chunks retrieved: {result['chunks_retrieved']}")
    print(f"[Reader]   : {result['reader_output'][:120]}...")
    print(f"[Analyzer] : method={sm.get('method') or 'Unknown'} | "
          f"model={sm.get('model') or 'Unknown'} | "
          f"task={sm.get('task') or 'Unknown'}")
    print(f"[Reviewer] : {result['verified_answer'][:120]}...")
    print(f"[Critic]   : {result['critique'][:120]}...")
    print(f"[Logs]     : {result.get('logs', [])}")

    # Fallback: if final answer is empty or errored
    answer = result["final_answer"]
    if not answer or answer == "Error occurred":
        answer = "I could not find this information in the document."

    # Evaluation metrics — warn only, never discard the answer
    metrics = evaluate(answer, result["context"])
    print(f"\nEvaluation: {metrics}")
    if not metrics["grounded"]:
        print("[Warning] Answer may not be fully grounded in the retrieved context.")

    return answer


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    user_query = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "What method is used for liver disease detection?"
    )

    # Build index once
    db, emb = build_pipeline()

    # Run pipeline
    answer = run_pipeline(user_query, vector_db=db, emb_model=emb)

    print(f"\n{'='*55}")
    print("FINAL ANSWER")
    print(f"{'='*55}")
    print(answer)
