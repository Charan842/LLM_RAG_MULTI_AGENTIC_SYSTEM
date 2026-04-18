"""
Module 8: Agent-to-Agent (A2A) Communication — Production Pipeline
-------------------------------------------------------------------
Full production architecture with 5 layers:

  1. Message-Based A2A   — structured message dicts between agents
  2. Shared + Centralized State — single state dict for the whole run
  3. Tool Registry        — TOOL_REGISTRY + execute_tool()
  4. Model Specialization — call_llm(role, prompt) with tier routing
  5. Orchestration        — dynamic agent flow from route_agents()

Flow (default):
  User → Refiner → Retriever → ContextBuilder → Reader
       → Analyzer → Reviewer → Critic → Explainer → User

Usage:
    from agents import get_agent_llm, agent_pipeline

    llm    = get_agent_llm()
    result = agent_pipeline("What method is used?", vector_db, llm)
    print(result["final_answer"])
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from langchain_ollama import OllamaLLM
from langchain_core.documents import Document
from typing import List

from vector_db import retrieve_context
from mcp import build_context, build_prompt, classify_query


# ── Shared State ──────────────────────────────────────────────────────────────
# Legacy key-value store — kept for backward compatibility.
shared_state: dict = {}


# ── Broadcast Messaging ───────────────────────────────────────────────────────
def broadcast_message(msg: str) -> None:
    """Broadcast Communication: announce a pipeline event to all observers."""
    print(f"[BROADCAST] {msg}")


# ── Message Factory ───────────────────────────────────────────────────────────

def make_message(
    sender: str,
    receiver: str,
    content: str,
    metadata: dict = None,
) -> dict:
    """
    Create a structured A2A message dict.

    Args:
        sender:   Name of the sending agent (e.g. "Refiner").
        receiver: Name of the intended recipient agent (e.g. "Retriever").
        content:  Primary payload — the agent's processed output string.
        metadata: Optional dict for secondary data that the next agent needs.

    Returns:
        {"sender", "receiver", "content", "metadata"}
    """
    return {
        "sender":   sender,
        "receiver": receiver,
        "content":  content,
        "metadata": metadata if metadata is not None else {},
    }


def _log_message(msg: dict) -> None:
    """Print a one-line [MESSAGE] log entry for observability."""
    preview = str(msg["content"])[:80].replace("\n", " ")
    print(f"[MESSAGE] {msg['sender']} → {msg['receiver']} | {preview}")


# ── Structured Memory Helpers ─────────────────────────────────────────────────

_NOT_FOUND = {
    "not mentioned", "not found", "n/a", "none", "unknown",
    "not specified", "not provided", "not stated", "",
}

_NOT_FOUND_PREFIXES = (
    "not mention", "not found", "not specif", "not explicit",
    "not provid", "not direct", "not clear", "not stated",
    "not given", "unknown", "n/a", "none",
)

_STOP_MARKERS = ("; ", " (", ", however", " but ", " although ",
                 " as per ", " e.g.", " i.e.", " mentioned on")


def _trim_field_value(value: str) -> str:
    lower = value.lower()
    for marker in _STOP_MARKERS:
        idx = lower.find(marker)
        if idx > 0:
            value = value[:idx]
            lower = value.lower()
    if len(value) > 100:
        value = value[:100].rsplit(" ", 1)[0]
    return value.strip(" .,;")


def _is_not_found(value: str) -> bool:
    norm = value.lower().strip("()., ")
    return norm in _NOT_FOUND or any(norm.startswith(p) for p in _NOT_FOUND_PREFIXES)


def _parse_structured_fields(text: str) -> dict:
    """
    Parse Analyzer LLM output (one 'Key: Value' line per field) into a dict.
    Values are trimmed of hedging text; not-found signals become None.
    """
    result: dict = {"method": None, "model": None, "dataset": None, "task": None}
    for line in text.strip().splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key   = key.strip().lower()
        value = _trim_field_value(value.strip())
        val   = None if _is_not_found(value) else value or None

        if key in ("method", "methodology", "approach"):
            result["method"]  = val
        elif key == "model":
            result["model"]   = val
        elif key in ("dataset", "data"):
            result["dataset"] = val
        elif key == "task":
            result["task"]    = val
    return result


def _memory_to_text(mem: dict) -> str:
    """Format a structured memory dict into a prompt-ready block."""
    lines = []
    for key in ("method", "model", "dataset", "task"):
        val = mem.get(key) or "Unknown"
        lines.append(f"  {key.capitalize()}: {val}")
    return "\n".join(lines)


# ── Hard Content Filter ───────────────────────────────────────────────────────
# Applied as a post-processing safety net on the final answer.
# Removes sentences that contain banned topics regardless of LLM compliance.

_BANNED_CONTENT_KEYWORDS = (
    "accuracy", "recall", "precision", "f1", "auc", "roc",
    " metric", " score", "dataset", " benchmark",
    "mortality", "cirrhosis", "hepatitis", "mitigate",
    "early identification",
)


def _strip_banned_sentences(text: str) -> str:
    """
    Remove sentences containing performance metrics, dataset names, or
    medical claims. Applied as a hard post-filter after every LLM call
    that produces user-facing output.

    Safety fallback: if ALL sentences are banned, return the original text
    unchanged so the caller can choose its own fallback.
    """
    if not text:
        return text
    sentences = [s.strip() for s in text.replace(".\n", ". ").split(". ") if s.strip()]
    kept = [s for s in sentences
            if not any(kw in s.lower() for kw in _BANNED_CONTENT_KEYWORDS)]
    if not kept:
        return ""   # signal to caller that nothing survived the filter
    result = ". ".join(kept).strip()
    if result and not result.endswith("."):
        result += "."
    return result


# ── Safe LLM Call ─────────────────────────────────────────────────────────────

def safe_llm_call(llm, prompt: str) -> str:
    """Error handling wrapper around llm.invoke()."""
    try:
        return llm.invoke(prompt)
    except Exception as e:
        print(f"[ERROR] LLM call failed: {e}")
        return "Error occurred"


# ── Tool Registry ─────────────────────────────────────────────────────────────
# Central registry of all callable tools.  Add new tools here to make them
# available to any agent without code changes elsewhere.

TOOL_REGISTRY: dict = {
    "retrieve_context": retrieve_context,
}


def execute_tool(name: str, tool_input: str, state: dict) -> list:
    """
    Centralized tool executor.

    Looks up `name` in TOOL_REGISTRY, calls the function with
    state["vector_db"] and state["k"], logs the invocation.

    Args:
        name:       Tool name (must be a key in TOOL_REGISTRY).
        tool_input: Primary input string (e.g. the search query).
        state:      Pipeline state dict (must contain "vector_db" and "k").

    Returns:
        Tool output (List[Document] for retrieve_context).

    Raises:
        KeyError: if name is not in TOOL_REGISTRY.
    """
    if name not in TOOL_REGISTRY:
        raise KeyError(f"[TOOL] Unknown tool: {name!r}")

    vector_db = state.get("vector_db")
    k         = state.get("k", 6)

    print(f"[TOOL] Called: {name} | input: {tool_input[:60]}")
    state["logs"].append(f"tool:{name}")

    return TOOL_REGISTRY[name](vector_db, tool_input, k=k)


# Kept for backward compatibility when state is not available
def retrieve_tool(vector_db, query: str, k: int = 6) -> List[Document]:
    """Legacy tool wrapper (used when state is not passed to retriever_agent)."""
    tool_call = {"tool": "retrieve_context", "input": query, "k": k}
    print(f"[TOOL CALL] {tool_call}")
    return retrieve_context(vector_db, query, k=k)


# ── Model Specialization ──────────────────────────────────────────────────────
# Maps agent roles to model tiers.  In a multi-model deployment, swap the
# llm object based on tier (see comment inside call_llm).

_MODEL_TIERS: dict = {
    "refiner":         "lightweight",   # rephrasing only
    "retriever":       "lightweight",   # no LLM — FAISS lookup
    "context_builder": "lightweight",   # no LLM — formatting
    "reader":          "strong",        # needs comprehension
    "analyzer":        "strong",        # needs structured extraction
    "reviewer":        "strong",        # needs verification
    "critic":          "strong",        # needs logical checking
    "explainer":       "lightweight",   # light polishing
}


def call_llm(role: str, prompt: str, llm, state: dict = None) -> str:
    """
    Role-aware LLM wrapper with tier logging.

    In production: swap `llm` based on `tier` to use a cheaper model for
    lightweight roles and a stronger model for reasoning-heavy roles.
    Currently single-model — the tier is logged for observability.

    Args:
        role:   Agent role name (determines tier from _MODEL_TIERS).
        prompt: Full prompt string.
        llm:    OllamaLLM instance to invoke.
        state:  Optional pipeline state (used for log appending).

    Returns:
        LLM response string.
    """
    tier       = _MODEL_TIERS.get(role, "strong")
    model_name = getattr(llm, "model", "unknown")

    print(f"[MODEL] Role: {role:<16} | Tier: {tier:<11} | Model: {model_name}")

    if state is not None:
        state["logs"].append(f"model:{role}:{tier}")

    # ── Production swap hook ──────────────────────────────────────────────────
    # if tier == "lightweight":
    #     llm = state["llm_pool"]["phi3"]
    # else:
    #     llm = state["llm_pool"]["llama3"]
    # ─────────────────────────────────────────────────────────────────────────

    return safe_llm_call(llm, prompt)


# ── LLM factory ───────────────────────────────────────────────────────────────

def get_agent_llm(
    model: str = "phi3",
    base_url: str = "http://localhost:11434",
    temperature: float = 0,
) -> OllamaLLM:
    """Return an Ollama LLM instance for the agent pipeline."""
    return OllamaLLM(model=model, base_url=base_url, temperature=temperature)


# ── Agent 1: Query Refiner ────────────────────────────────────────────────────
# DESIGN PATTERN — Plan & Execute (planning phase)

def query_refiner_agent(
    message: dict,
    llm: OllamaLLM,
    state: dict = None,
) -> dict:
    """
    Rewrite the user query to be more retrieval-friendly.

    Reads:  message["content"] — raw user query.
    Writes: state["refined_query"]
    Returns message addressed to "Retriever".
    """
    user_query = message["content"]

    prompt = (
        "Use ONLY the provided context. Do NOT add, infer, or introduce any new information.\n"
        "If unsure, return only the exact text from context.\n\n"
        "Rewrite the query below to be more specific and retrieval-friendly.\n"
        "Do NOT introduce new concepts, model names, or datasets not present in the original query.\n"
        "Keep the same topic and intent — only make it more precise.\n"
        "Return ONLY the rewritten query — no explanation.\n\n"
        f"Original Query: {user_query}\n"
        "Refined Query:"
    )
    refined = call_llm("refiner", prompt, llm, state).strip()
    if not refined or refined == "Error occurred":
        refined = user_query

    if state is not None:
        state["refined_query"] = refined
        state["logs"].append("refiner_done")
        print(f"[STATE] Updated: refined_query")

    return make_message(
        sender="Refiner",
        receiver="Retriever",
        content=refined,
        metadata={"user_query": user_query},
    )


# ── Agent 2: Retriever ────────────────────────────────────────────────────────
# DESIGN PATTERN — Plan & Execute (execution phase)

def retriever_agent(
    message: dict,
    vector_db,
    k: int = 6,
    state: dict = None,
) -> dict:
    """
    Fetch the top-k most relevant chunks.
    Uses execute_tool() when state is available; falls back to retrieve_tool().

    Reads:  message["content"] — refined query.
    Writes: state["docs"]
    Returns message addressed to "ContextBuilder".
    """
    refined_query = message["content"]
    user_query    = message["metadata"].get("user_query", refined_query)

    if state is not None:
        docs = execute_tool("retrieve_context", refined_query, state)
        state["docs"] = docs
        state["logs"].append("retriever_done")
        print(f"[STATE] Updated: docs ({len(docs)} chunks)")
    else:
        docs = retrieve_tool(vector_db, refined_query, k=k)

    return make_message(
        sender="Retriever",
        receiver="ContextBuilder",
        content=refined_query,
        metadata={"docs": docs, "user_query": user_query},
    )


# ── Agent 3: Context Builder ──────────────────────────────────────────────────

def context_builder_agent(
    message: dict,
    query_type: str = "general",
    state: dict = None,
) -> dict:
    """
    Format retrieved chunks into a structured <RETRIEVED_CONTEXT> block.

    Reads:  message["metadata"]["docs"] — Document list.
    Writes: state["context"]
    Returns message addressed to "Reader".
    """
    docs       = message["metadata"].get("docs", [])
    user_query = message["metadata"].get("user_query", "")

    context = build_context(docs, query_type)

    if state is not None:
        state["context"] = context
        state["logs"].append("context_builder_done")
        print(f"[STATE] Updated: context")

    return make_message(
        sender="ContextBuilder",
        receiver="Reader",
        content=context,
        metadata={"user_query": user_query},
    )


# ── Agent 4: Reader ───────────────────────────────────────────────────────────
# DESIGN PATTERN — ReAct (Reason + Act)

def reader_agent(
    message: dict,
    llm: OllamaLLM,
    state: dict = None,
) -> dict:
    """
    Extract a raw answer strictly from the context.

    Reads:  message["content"] — context block; message["metadata"]["user_query"].
    Writes: state["reader_output"]
    Returns message addressed to "Analyzer".
    """
    context    = message["content"]
    user_query = message["metadata"].get("user_query", "")

    prompt = (
        "Use ONLY the provided context.\n"
        "DO NOT add, infer, or introduce any new information.\n"
        "If unsure, return only the exact text from context.\n\n"
        "Think step-by-step before answering.\n"
        "Extract ONLY the exact answer from the context.\n"
        "Return exact phrases from context — no paraphrasing, no inference.\n"
        "If the answer is not explicitly present in the context, say: "
        "'Not found in the provided context.' — nothing else.\n"
        "Begin your response with a capital letter.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {user_query}\n\n"
        "Answer:"
    )
    result = call_llm("reader", prompt, llm, state).strip()

    if state is not None:
        state["reader_output"] = result
        state["logs"].append("reader_done")
        print(f"[STATE] Updated: reader_output")

    return make_message(
        sender="Reader",
        receiver="Analyzer",
        content=result,
        metadata={"context": context, "user_query": user_query},
    )


# ── Agent 5: Analyzer ─────────────────────────────────────────────────────────
# DESIGN PATTERN — ReAct (Reason + Act)

def analyzer_agent(
    message: dict,
    llm: OllamaLLM,
    state: dict = None,
) -> dict:
    """
    Extract structured fields (method, model, dataset, task).
    Uses Reader's output as an extraction hint alongside context.

    Reads:  message["content"] (reader output, forwarded to Reviewer);
            message["metadata"]["context"] and ["user_query"].
    Writes: state["analysis"], state["structured_fields"]
    Returns message addressed to "Reviewer" (content = reader_output).
    """
    reader_output = message["content"]
    context       = message["metadata"].get("context", "")
    user_query    = message["metadata"].get("user_query", "")

    prompt = (
        "Use ONLY the provided context and the reader's extracted answer.\n"
        "DO NOT add, infer, or introduce any new information.\n"
        "If a phrase appears in the reader's answer OR in the context, extract it.\n"
        "Return a SHORT PHRASE (5-7 words max) — no sentences, no explanations.\n"
        "Do NOT write 'however', 'unclear', 'mentioned on page', or qualifiers.\n"
        "If a field is not present in either source, write ONLY: Not mentioned\n\n"
        "Field definitions:\n"
        "  Method  = overall approach or technique "
        "(e.g. hybrid quantum-classical approach)\n"
        "  Model   = specific algorithm, network, or model type "
        "(e.g. deep learning model)\n"
        "  Dataset = data used for training or evaluation "
        "(e.g. ILPD dataset)\n"
        "  Task    = what the system is used for "
        "(e.g. liver disease classification)\n\n"
        f"Reader's extracted answer (use as extraction hint):\n{reader_output}\n\n"
        "Context:\n"
        f"{context}\n\n"
        f"Question: {user_query}\n\n"
        "Extract (one field per line, short phrase only):\n"
        "Method: (phrase from context/reader, or 'Not mentioned')\n"
        "Model: (phrase from context/reader, or 'Not mentioned')\n"
        "Dataset: (phrase from context/reader, or 'Not mentioned')\n"
        "Task: (phrase from context/reader, or 'Not mentioned')\n"
    )
    raw_analysis      = call_llm("analyzer", prompt, llm, state).strip()
    structured_fields = _parse_structured_fields(raw_analysis)

    if state is not None:
        state["analysis"]          = raw_analysis
        state["structured_fields"] = structured_fields
        state["logs"].append("analyzer_done")
        print(f"[STATE] Updated: analysis + structured_fields")

    return make_message(
        sender="Analyzer",
        receiver="Reviewer",
        content=reader_output,
        metadata={
            "context":           context,
            "analysis":          raw_analysis,
            "structured_fields": structured_fields,
            "user_query":        user_query,
        },
    )


# ── Agent 6: Reviewer ─────────────────────────────────────────────────────────
# DESIGN PATTERN — Reflection

def reviewer_agent(
    message: dict,
    llm: OllamaLLM,
    structured_memory: dict = None,
    state: dict = None,
) -> dict:
    """
    Verify the reader's answer against the context.
    Uses structured memory as a reference cross-check.

    Reads:  message["content"] — reader output; ["metadata"]["context"].
    Writes: state["verified_answer"]
    Returns message addressed to "Critic".
    """
    reader_output = message["content"]
    context       = message["metadata"].get("context", "")
    memory_text   = _memory_to_text(structured_memory) if structured_memory else "  (not yet available)"

    prompt = (
        "Use ONLY the provided context.\n"
        "DO NOT add, infer, or introduce any new information.\n"
        "If unsure, return only the exact text from context.\n\n"
        "Use structured memory only as reference. "
        "DO NOT override the provided context. Context is the source of truth.\n\n"
        f"Known facts (reference only):\n{memory_text}\n\n"
        "TASK: Return the answer EXACTLY AS GIVEN.\n"
        "The ONLY permitted change: remove sentences not found in the context.\n"
        "If every sentence is supported, return the answer UNCHANGED word-for-word.\n"
        "DO NOT ADD any new sentences or phrases — even if they appear in the context.\n"
        "DO NOT mention: accuracy, recall, precision, performance metrics, "
        "dataset names, disease subtypes, or benchmark comparisons.\n"
        "Begin your response with a capital letter.\n"
        "Return ONLY the corrected answer — no explanation, no preamble.\n\n"
        f"Context:\n{context}\n\n"
        f"Answer to verify:\n{reader_output}\n\n"
        "Verified Answer:"
    )
    verified = call_llm("reviewer", prompt, llm, state).strip()

    if state is not None:
        state["verified_answer"] = verified
        state["logs"].append("reviewer_done")
        print(f"[STATE] Updated: verified_answer")

    return make_message(
        sender="Reviewer",
        receiver="Critic",
        content=verified,
        metadata={"context": context},
    )


# ── Agent 7: Critic ───────────────────────────────────────────────────────────
# DESIGN PATTERN — Reflection

def critic_agent(
    message: dict,
    llm: OllamaLLM,
    structured_memory: dict = None,
    state: dict = None,
) -> dict:
    """
    Improve completeness and logical correctness of the reviewed answer.

    Reads:  message["content"] — verified answer; ["metadata"]["context"].
    Writes: state["critique"]
    Returns message addressed to "Explainer".
    """
    reviewed_answer = message["content"]
    context         = message["metadata"].get("context", "")
    memory_text     = _memory_to_text(structured_memory) if structured_memory else "  (not yet available)"

    prompt = (
        "Use ONLY the provided context.\n"
        "DO NOT add, infer, or introduce any new information.\n"
        "If unsure, return only the exact text from context.\n\n"
        "Use structured memory only as reference. "
        "DO NOT override the provided context. Context is the source of truth.\n\n"
        f"Known facts (reference only):\n{memory_text}\n\n"
        "TASK: Polish wording only — do NOT add any new content.\n"
        "Only refine the wording of the existing answer for clarity.\n"
        "If anything in the answer is unsupported by the context, remove it.\n"
        "DO NOT mention: accuracy, recall, precision, performance metrics, "
        "dataset names, disease subtypes, or benchmark comparisons.\n"
        "If nothing needs to change, return the answer exactly as given.\n"
        "Begin your response with a capital letter.\n"
        "Return the refined answer only — no explanation, no preamble.\n\n"
        f"Context:\n{context}\n\n"
        f"Answer to refine:\n{reviewed_answer}\n\n"
        "Refined Answer:"
    )
    critique = call_llm("critic", prompt, llm, state).strip()

    if state is not None:
        state["critique"] = critique
        state["logs"].append("critic_done")
        print(f"[STATE] Updated: critique")

    return make_message(
        sender="Critic",
        receiver="Explainer",
        content=critique,
        metadata={},
    )


# ── Agent 8: Explainer ────────────────────────────────────────────────────────

def explainer_agent(
    message: dict,
    llm: OllamaLLM,
    structured_memory: dict = None,
    state: dict = None,
) -> dict:
    """
    Produce the final user-facing answer, grounded in structured memory.

    Strategy:
        1. Build a deterministic template from structured memory (zero hallucination).
        2. If template exists → return it directly, LLM skipped (prevents prior-knowledge
           contamination from phi3 inserting irrelevant dataset names / model types).
           If no template → LLM constructs from critic's answer with hard post-filter.
        3. Fallback chain: LLM result → template → Critic's answer.

    Reads:  message["content"] — Critic's answer; structured_memory.
    Writes: state["final_answer"]
    Returns message addressed to "User".
    """
    critic_answer = message["content"]

    # ── 1. Deterministic template from structured memory ──────────────────────
    template_answer = None
    if structured_memory and any(structured_memory.values()):
        method = structured_memory.get("method")
        model  = structured_memory.get("model")
        task   = structured_memory.get("task")

        parts = []
        if method:
            # lowercase first char: "The paper uses a hybrid..." not "...uses A hybrid"
            method_lc = method[0].lower() + method[1:] if len(method) > 1 else method.lower()
            parts.append(f"The paper uses {method_lc}")
        if model and model != method:
            model_lc = model[0].lower() + model[1:] if len(model) > 1 else model.lower()
            parts.append(f"specifically employing {model_lc}")
        if task:
            task_lc = task[0].lower() + task[1:] if len(task) > 1 else task.lower()
            parts.append(f"for {task_lc}")

        if parts:
            template_answer = " ".join(parts) + "."

    memory_text = _memory_to_text(structured_memory) if structured_memory else "  (unavailable)"

    # ── 2. Template-first: skip LLM when template is available ───────────────
    # phi3 overwrites precise extracted terms with prior knowledge (e.g. it
    # knows quantum-classical papers often use CIFAR-10 and inserts it even
    # when the context is about liver disease).  The template is deterministic
    # and hallucination-free — no LLM pass needed when it exists.
    if template_answer:
        result = template_answer
        print("[Explainer] Using deterministic template (LLM skipped).")
    else:
        # No structured memory: LLM must construct from critic's answer.
        prompt = (
            "Return a precise and concise answer using the EXACT technical terms "
            "from the answer provided below.\n\n"
            "Rules:\n"
            "- Use the EXACT technical terms from the answer — "
            "do NOT replace or generalize them\n"
            "- Do NOT use vague words like 'novel', 'technique', 'innovative', "
            "'unspecified', 'integrates', 'advanced' when specific terms exist\n"
            "- Do NOT simplify, paraphrase, or explain technical concepts\n"
            "- Do NOT remove any important keyword\n"
            "- Do NOT mention: dataset names, accuracy, recall, precision, "
            "metrics, disease subtypes, benchmarks\n"
            "- Answer in ONE sentence of 15 words or fewer\n"
            "- If the answer already meets all rules, return it EXACTLY AS GIVEN\n\n"
            f"Known facts (for reference):\n{memory_text}\n\n"
            f"Answer:\n{critic_answer}\n\n"
            "Final Answer (one sentence, exact terms, ≤15 words):"
        )
        result = call_llm("explainer", prompt, llm, state).strip()

        # Hard post-filter
        filtered = _strip_banned_sentences(result)
        if filtered:
            result = filtered
        if not result or result == "Error occurred":
            result = critic_answer

    # ── 3. Fallback chain ─────────────────────────────────────────────────────
    if not result or result == "Error occurred":
        result = template_answer or critic_answer

    if state is not None:
        state["final_answer"] = result
        state["logs"].append("explainer_done")
        print(f"[STATE] Updated: final_answer")

    return make_message(
        sender="Explainer",
        receiver="User",
        content=result,
        metadata={},
    )


# ── Final Safety Filter ───────────────────────────────────────────────────────

def grounding_filter(answer: str, context: str) -> str:
    """
    Sentence-level safety filter: remove sentences where ZERO content
    words (>4 chars) appear in the context, and remove meta-commentary
    sentences that describe absence of information.
    """
    if not answer or not context:
        return "Not found in the provided context."

    context_lower = context.lower()
    sentences = [s.strip() for s in answer.replace(".\n", ". ").split(". ") if s.strip()]
    kept = []

    _meta_markers = (
        "not provided", "not mentioned", "not found", "not specified",
        "not explicitly", "not available", "not stated", "not clear",
        "are not provided", "is not provided", "however,", "however ",
    )

    for sentence in sentences:
        s_lower = sentence.lower()
        if any(marker in s_lower for marker in _meta_markers):
            continue
        words = [w.strip(".,;:!?") for w in s_lower.split()
                 if len(w.strip(".,;:!?")) > 4]
        if not words:
            kept.append(sentence)
            continue
        matched = sum(1 for w in words if w in context_lower)
        if matched >= 1:
            kept.append(sentence)

    filtered = ". ".join(kept).strip()
    if filtered and not filtered.endswith("."):
        filtered += "."
    return filtered if filtered else answer


# ── Full 8-Agent Pipeline ─────────────────────────────────────────────────────

def agent_pipeline(
    user_query: str,
    vector_db,
    llm: OllamaLLM,
    k: int = 6,
    structured_memory: dict = None,
    flow: list = None,
    state: dict = None,
) -> dict:
    """
    Run agents sequentially according to `flow`, passing structured messages.

    Args:
        user_query:        Raw natural language question.
        vector_db:         FAISS index from build_vector_db() / load_index().
        llm:               OllamaLLM instance from get_agent_llm().
        k:                 Number of chunks to retrieve (default 6).
        structured_memory: Dict populated in-place by Analyzer.
        flow:              Ordered list of agent names to run.
                           If None, the full 8-agent pipeline executes.
        state:             Centralized state dict (created here if None).

    Returns:
        Dict with all intermediate outputs, 'final_answer', 'structured_memory',
        'flow', and 'logs'.
    """
    # ── Initialize / reset shared state ──────────────────────────────────────
    shared_state.clear()
    shared_state["original_query"] = user_query

    # ── Initialize / reset structured memory ─────────────────────────────────
    if structured_memory is None:
        structured_memory = {"method": None, "model": None, "dataset": None, "task": None}
    else:
        structured_memory.update({"method": None, "model": None, "dataset": None, "task": None})

    # ── Initialize centralized state ──────────────────────────────────────────
    if state is None:
        state = {
            "query":             user_query,
            "refined_query":     None,
            "docs":              None,
            "context":           None,
            "reader_output":     None,
            "analysis":          None,
            "structured_fields": None,
            "verified_answer":   None,
            "critique":          None,
            "final_answer":      None,
            "query_type":        None,
            "structured_memory": structured_memory,
            "logs":              [],
        }
    # Inject infrastructure into state so execute_tool / call_llm can use it
    state["vector_db"] = vector_db
    state["llm"]       = llm
    state["k"]         = k

    # ── Classify query type (Dynamic MCP) ─────────────────────────────────────
    query_type = classify_query(user_query)
    shared_state["query_type"] = query_type
    state["query_type"]        = query_type

    # ── Determine flow if not provided by orchestrator ─────────────────────────
    _default_flow = [
        "refiner", "retriever", "context_builder",
        "reader", "analyzer", "reviewer", "critic", "explainer",
    ]
    if flow is None:
        flow = _default_flow

    print(f"[ORCHESTRATOR] Executing flow: {' → '.join(flow)}")
    broadcast_message(f"Pipeline started | query: {user_query}")

    # ── Agent dispatch ─────────────────────────────────────────────────────────
    msg = make_message("User", flow[0].capitalize(), content=user_query)
    _log_message(msg)

    for agent_name in flow:

        if agent_name == "refiner":
            print("[Agent] Query Refiner  — refining query ...")
            msg = query_refiner_agent(msg, llm, state)
            _log_message(msg)
            shared_state["refined_query"] = msg["content"]
            print(f"        Refined: {msg['content']}")
            broadcast_message(f"Retrieval starting | refined: {msg['content']}")

        elif agent_name == "retriever":
            print("[Agent] Retriever      — fetching chunks ...")
            msg = retriever_agent(msg, vector_db, k=k, state=state)
            _log_message(msg)
            shared_state["chunks_retrieved"] = len(msg["metadata"]["docs"])
            print(f"        Chunks found: {shared_state['chunks_retrieved']}")

        elif agent_name == "context_builder":
            print("[Agent] Context Builder — structuring context ...")
            msg = context_builder_agent(msg, query_type, state)
            _log_message(msg)
            shared_state["context"] = msg["content"]
            broadcast_message("Context ready — starting LLM agents")

        elif agent_name == "reader":
            print("[Agent] Reader         — extracting answer ...")
            msg = reader_agent(msg, llm, state)
            _log_message(msg)
            shared_state["reader_output"] = msg["content"]

            # When Analyzer is skipped, seed structured_memory from Reader output
            # so the Explainer template can fire without hallucinating.
            if "analyzer" not in flow:
                reader_text = msg["content"]
                if (reader_text
                        and "not found" not in reader_text.lower()
                        and "error" not in reader_text.lower()):
                    method_seed = _trim_field_value(reader_text.rstrip("."))
                    if method_seed and not _is_not_found(method_seed):
                        structured_memory["method"] = method_seed
                        state["structured_memory"] = structured_memory
                        print(f"[STATE] Seeded structured_memory.method from Reader "
                              f"(analyzer skipped): {method_seed[:60]}")

        elif agent_name == "analyzer":
            print("[Agent] Analyzer       — extracting structured fields ...")
            msg = analyzer_agent(msg, llm, state)
            _log_message(msg)
            shared_state["analysis"] = msg["metadata"]["analysis"]

            # Populate structured memory from Analyzer's parsed fields
            structured_fields = msg["metadata"].get("structured_fields", {})
            structured_memory.update(
                {f: v for f, v in structured_fields.items() if v is not None}
            )
            state["structured_memory"] = structured_memory

            print("[STRUCTURED MEMORY]")
            for key in ("method", "model", "dataset", "task"):
                print(f"  {key}: {structured_memory.get(key) or 'Unknown'}")
            print(f"[STATE] Updated: structured_memory")
            broadcast_message("Extraction complete — starting reflection agents")

        elif agent_name == "reviewer":
            print("[Agent] Reviewer       — verifying against context ...")
            msg = reviewer_agent(msg, llm, structured_memory, state)
            _log_message(msg)
            shared_state["verified_answer"] = msg["content"]

        elif agent_name == "critic":
            print("[Agent] Critic         — checking completeness ...")
            msg = critic_agent(msg, llm, structured_memory, state)
            _log_message(msg)
            shared_state["critique"] = msg["content"]

        elif agent_name == "explainer":
            print("[Agent] Explainer      — producing final answer ...")
            msg = explainer_agent(msg, llm, structured_memory, state)
            _log_message(msg)
            final = msg["content"]

            if not final or final == "Error occurred":
                final = (
                    state.get("critique")
                    or shared_state.get("critique")
                    or "I could not find this information in the document."
                )

            print("[Safety] Grounding filter — removing ungrounded content ...")
            context_for_filter = state.get("context") or shared_state.get("context", "")
            final = grounding_filter(final, context_for_filter)

            state["final_answer"]        = final
            shared_state["final_answer"] = final
            print(f"[STATE] Updated: final_answer")

    broadcast_message("Pipeline complete")

    # ── Build result dict ──────────────────────────────────────────────────────
    return {
        "original_query":    user_query,
        "query_type":        query_type,
        "refined_query":     state.get("refined_query")    or shared_state.get("refined_query", ""),
        "chunks_retrieved":  shared_state.get("chunks_retrieved", 0),
        "context":           state.get("context")          or shared_state.get("context", ""),
        "reader_output":     state.get("reader_output")    or shared_state.get("reader_output", ""),
        "analysis":          state.get("analysis")         or shared_state.get("analysis", ""),
        "verified_answer":   state.get("verified_answer")  or shared_state.get("verified_answer", ""),
        "critique":          state.get("critique")         or shared_state.get("critique", ""),
        "final_answer":      state.get("final_answer")     or "I could not find this information in the document.",
        "structured_memory": structured_memory,
        "flow":              flow,
        "logs":              state.get("logs", []),
    }


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from data_ingestion import load_and_clean_pdf
    from chunking import chunk_documents
    from embeddings import get_embedding_model
    from vector_db import build_vector_db

    pdf_path   = sys.argv[1] if len(sys.argv) > 1 else "../data/sample_paper.pdf"
    user_query = sys.argv[2] if len(sys.argv) > 2 else "What method is used for liver disease detection?"

    pages     = load_and_clean_pdf(pdf_path)
    chunks    = chunk_documents(pages)
    emb_model = get_embedding_model()
    db        = build_vector_db(chunks, emb_model)

    llm    = get_agent_llm()
    result = agent_pipeline(user_query, db, llm)

    print(f"\nOriginal query  : {result['original_query']}")
    print(f"Refined query   : {result['refined_query']}")
    print(f"Chunks retrieved: {result['chunks_retrieved']}")
    print(f"Flow executed   : {' → '.join(result['flow'])}")
    print(f"\n[Reader]\n{result['reader_output']}")
    print(f"\n[Analyzer]\n{result['analysis']}")
    print(f"\n[Reviewer]\n{result['verified_answer']}")
    print(f"\n[Critic]\n{result['critique']}")
    print(f"\n[Final Answer]\n{result['final_answer']}")
    print(f"\n[Logs]\n{result['logs']}")
