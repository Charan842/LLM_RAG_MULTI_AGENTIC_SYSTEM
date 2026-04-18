"""
Module 2: Environment Setup
----------------------------
Validates Python version, required packages, Ollama connectivity,
and loads configuration from a .env file.

Usage:
    from src.env_setup import load_config, validate_environment
    config = load_config()
"""

import sys
import os
import importlib
import requests
from dotenv import load_dotenv


# ── Constants ────────────────────────────────────────────────────────────────

REQUIRED_PACKAGES = [
    "langchain",
    "faiss",
    "sentence_transformers",
    "fitz",        # pymupdf
    "dotenv",      # python-dotenv
    "streamlit",
    "pydantic",
    "requests",
]

REQUIRED_ENV_KEYS = [
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "EMBEDDING_MODEL",
    "FAISS_INDEX_PATH",
]

DEFAULT_ENV_CONTENT = """\
# RAG System Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=mistral
EMBEDDING_MODEL=all-MiniLM-L6-v2
FAISS_INDEX_PATH=data/faiss_index
CHUNK_SIZE=500
CHUNK_OVERLAP=50
"""


# ── Checks ───────────────────────────────────────────────────────────────────

def check_python_version(min_version: tuple = (3, 10)) -> bool:
    """Return True if running Python >= min_version."""
    ok = sys.version_info >= min_version
    status = "OK" if ok else "FAIL"
    print(f"[{status}] Python {sys.version.split()[0]} (required >= {'.'.join(map(str, min_version))})")
    return ok


def check_packages() -> bool:
    """Return True if all required packages are importable."""
    missing = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"[FAIL] Missing packages: {missing}")
        print(f"       Fix: pip install {' '.join(missing)}")
        return False

    print(f"[OK] All {len(REQUIRED_PACKAGES)} required packages found.")
    return True


def check_ollama(base_url: str | None = None) -> bool:
    """
    Return True if Ollama API is reachable and 'mistral' model is available.
    base_url defaults to OLLAMA_BASE_URL env var or http://localhost:11434.
    """
    url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        resp = requests.get(f"{url}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        print(f"[OK] Ollama reachable at {url}")
        print(f"     Available models: {models}")
        if not any("mistral" in m for m in models):
            print("     WARNING: 'mistral' not listed — run: ollama pull mistral")
        return True
    except requests.exceptions.ConnectionError:
        print(f"[FAIL] Cannot reach Ollama at {url}. Start it with: ollama serve")
        return False
    except Exception as e:
        print(f"[FAIL] Ollama check error: {e}")
        return False


# ── .env helpers ─────────────────────────────────────────────────────────────

def create_env_file(path: str = ".env") -> None:
    """Write a default .env file only if one does not already exist."""
    if os.path.exists(path):
        print(f"[SKIP] .env already exists at {os.path.abspath(path)}")
        return
    with open(path, "w") as f:
        f.write(DEFAULT_ENV_CONTENT)
    print(f"[OK] .env created at {os.path.abspath(path)}")


def load_config(env_path: str = ".env") -> dict:
    """
    Load .env file and return a dict of required configuration keys.

    Raises:
        ValueError: if any required key is missing.
    """
    load_dotenv(dotenv_path=env_path)

    config = {}
    missing = []
    for key in REQUIRED_ENV_KEYS:
        value = os.getenv(key)
        if value:
            config[key] = value
        else:
            missing.append(key)

    # Include optional keys if present
    for key in ("CHUNK_SIZE", "CHUNK_OVERLAP"):
        value = os.getenv(key)
        if value:
            config[key] = value

    if missing:
        raise ValueError(
            f"Missing required keys in .env: {missing}\n"
            f"Add them to {os.path.abspath(env_path)}"
        )

    return config


# ── Full validation ───────────────────────────────────────────────────────────

def validate_environment(env_path: str = ".env") -> dict:
    """
    Run all environment checks and return the loaded config dict.

    Raises:
        SystemExit: if any critical check fails.
    """
    print("=" * 45)
    print("Environment Validation")
    print("=" * 45)

    python_ok = check_python_version()
    packages_ok = check_packages()

    create_env_file(env_path)
    config = load_config(env_path)
    env_ok = bool(config)

    ollama_ok = check_ollama(config.get("OLLAMA_BASE_URL"))

    print("=" * 45)
    results = {
        "Python >= 3.10": python_ok,
        "Packages installed": packages_ok,
        ".env loaded": env_ok,
        "Ollama reachable": ollama_ok,
    }
    all_pass = all(results.values())
    for name, status in results.items():
        print(f"  [{'PASS' if status else 'FAIL'}] {name}")

    print("=" * 45)
    if all_pass:
        print("Environment successfully configured.")
    else:
        print("Fix FAIL items above before proceeding.")
        sys.exit(1)

    return config


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = validate_environment()
    print("\nLoaded config:")
    for k, v in config.items():
        print(f"  {k} = {v}")
