"""
Configuration for X-Forge Forensics RAG & LLM Engine.
Reads from environment variables with fallback defaults.
"""
from __future__ import annotations

import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
KB_DIR = BASE_DIR / "rag" / "kb"
CHROMA_DIR = BASE_DIR / "rag" / "vector_store"
REPORTS_DIR = BASE_DIR / "reports"

# LLM Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "llama").lower().strip()
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
LLM_API_URL = os.getenv("LLM_API_URL", "http://localhost:11434/api/generate")
LLM_EMBED_URL = os.getenv("LLM_EMBED_URL", "http://localhost:11434/api/embeddings")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "120"))
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

# RAG Configuration
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))
RAG_SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.08"))
