# Production RAG System — 8-Agent A2A Pipeline

A fully local Retrieval-Augmented Generation (RAG) system built from scratch using Ollama, FAISS, and LangChain. No OpenAI API key required.

## Architecture

```
User Query
    ↓
[Agent 1] Query Refiner      — rewrites query for better retrieval
    ↓
[Agent 2] Retriever          — FAISS similarity search (top-k chunks)
    ↓
[Agent 3] Context Builder    — MCP-formatted context block
    ↓
[Agent 4] Reader             — extracts raw answer from context
    ↓
[Agent 5] Analyzer           — extracts structured fields (method/model/dataset/task)
    ↓
[Agent 6] Reviewer           — verifies answer against context
    ↓
[Agent 7] Critic             — checks completeness and removes unsupported content
    ↓
[Agent 8] Explainer          — produces clean final answer (template-first, no hallucination)
    ↓
Final Answer
```

## Production Features

| Layer | Component | Description |
|-------|-----------|-------------|
| Orchestration | `route_agents(query_type)` | Dynamic flow — skips unused agents per query type |
| State | Centralized `state` dict | Single source of truth passed through the entire pipeline |
| Tool Registry | `TOOL_REGISTRY` + `execute_tool()` | Pluggable tools callable by any agent |
| Model Tiers | `_MODEL_TIERS` + `call_llm()` | Role-aware model routing with swap hook |
| MCP | `classify_query()` + `build_context()` | Adaptive chunk filtering based on query intent |
| Memory | `structured_memory` dict | Typed fields (method / model / dataset / task) |
| Safety | `grounding_filter()` + `_strip_banned_sentences()` | Multi-layer hallucination removal |

## Dynamic Routing

| Query Type | Agents Used | Skip |
|------------|-------------|------|
| `method` | refiner → retriever → context\_builder → reader → reviewer → critic → explainer | Analyzer |
| `data` | Full 8-agent pipeline | — |
| `comparison` | Full 8-agent pipeline | — |
| `general` | refiner → retriever → context\_builder → reader → explainer | Analyzer, Reviewer, Critic |

## Design Patterns

| Pattern | Agents |
|---------|--------|
| ReAct (Reason + Act) | Reader (4), Analyzer (5) |
| Plan & Execute | Query Refiner (1) = Plan, Retriever (2) = Execute |
| Reflection | Reviewer (6), Critic (7) |

## Tech Stack

- **LLM**: [Ollama](https://ollama.ai) — `phi3` (agents), `llama3` (query refinement)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, fully local)
- **Vector DB**: FAISS (in-memory, saved to disk)
- **Framework**: LangChain (document loading, text splitting, FAISS wrapper)
- **PDF**: PyMuPDF / pypdf via LangChain `PyPDFLoader`

## Project Structure

```
LLM_PROJECT/
├── src/
│   ├── main.py              # Full integration pipeline + route_agents()
│   ├── agents.py            # All 8 agents + Tool Registry + Model Tiers
│   ├── mcp.py               # Model Context Protocol — classify_query, build_context
│   ├── vector_db.py         # FAISS build / retrieve / save / load
│   ├── embeddings.py        # HuggingFace embedding model factory
│   ├── chunking.py          # RecursiveCharacterTextSplitter wrapper
│   ├── data_ingestion.py    # PDF loader + text cleaner
│   ├── query_refinement.py  # Standalone query refinement module
│   ├── env_setup.py         # Environment validation helper
│   └── frameworks.txt       # CrewAI / LangGraph / AutoGen mapping
├── model_notebooks/
│   ├── module2.ipynb        # Environment setup
│   ├── module3.ipynb        # Data ingestion
│   ├── module4.ipynb        # Text chunking
│   ├── module5.ipynb        # Embeddings
│   ├── module6.ipynb        # FAISS vector DB
│   ├── module7.ipynb        # MCP + query refinement
│   ├── module8.ipynb        # Full 8-agent pipeline
│   └── module_query_refinement.ipynb
├── data/
│   └── sample_paper.pdf     # Test document (liver disease detection paper)
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup

### 1. Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai/download) installed and running

### 2. Pull required models

```bash
ollama pull phi3
ollama pull llama3
```

### 3. Install dependencies

```bash
python -m venv llm_env
# Windows:
llm_env\Scripts\activate
# macOS/Linux:
source llm_env/bin/activate

pip install -r requirements.txt
```

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env if needed (defaults work out of the box)
```

### 5. Run

```bash
cd src
python main.py
```

With a custom query:

```bash
python main.py "What dataset is used in the paper?"
```

## Sample Output

```
[ORCHESTRATOR] query_type='method' → flow: refiner → retriever → ... → explainer
[MODEL] Role: reader           | Tier: strong      | Model: phi3
[STATE] Seeded structured_memory.method from Reader (analyzer skipped)
[Explainer] Using deterministic template (LLM skipped).

FINAL ANSWER
The paper uses a hybrid quantum-classical approach using a deep learning model.
```

## Notebooks

Step-by-step Jupyter notebooks walk through each module:

```bash
jupyter lab
```

Open `model_notebooks/module8.ipynb` to run the full pipeline interactively.

## Framework Mapping

This system is a from-scratch implementation equivalent to:

| Framework | This System |
|-----------|-------------|
| **CrewAI** | `agent_pipeline()` = Crew; each agent function = Task |
| **LangGraph** | `state` dict = StateGraph; agent functions = Nodes; sequential calls = Edges |
| **AutoGen** | Reader/Analyzer = AssistantAgent; Critic/Reviewer = UserProxyAgent |
