"""
Context-Aware Forensic Knowledge Retriever.
Transforms structured machine learning findings into targeted RAG queries
and retrieves grounded knowledge chunks from the vector database.
"""
from __future__ import annotations

from typing import Any

from rag.config import RAG_TOP_K
from rag.vector_db import ForensicVectorDB

# Singleton vector DB instance
_db_instance: ForensicVectorDB | None = None


def get_vector_db() -> ForensicVectorDB:
    global _db_instance
    if _db_instance is None:
        _db_instance = ForensicVectorDB()
    return _db_instance


def build_context_aware_query(analysis: dict[str, Any]) -> str:
    """
    Construct a precise, context-aware RAG query from ML analysis outputs.
    Avoids generic cybersecurity terms — focuses strictly on observed evidence.
    """
    verdict = (analysis.get("verdict") or "UNCERTAIN").upper()
    ff = analysis.get("fullface") or {}
    mo = analysis.get("mouth") or {}
    av = analysis.get("av") or {}
    segments = analysis.get("flagged_segments") or []

    query_parts: list[str] = []

    # Check mouth / perioral specialization
    mo_prob = mo.get("top30_prob")
    if isinstance(mo_prob, (int, float)) and mo_prob >= 0.60:
        query_parts.append("perioral mouth manipulation Wav2Lip lip sync synthesis boundary artifacts")

    # Check temporal anomalies
    if segments:
        query_parts.append("temporal inconsistency inter-frame facial landmark jitter BiLSTM")

    # Check audio-visual sync
    if av.get("available"):
        ned = av.get("ned")
        if isinstance(ned, (int, float)) and ned >= 0.40:
            query_parts.append("audio visual synchronization Normalized Edit Distance NED Auto-AVSR Whisper mismatch")

    # Check full face anomalies
    ff_prob = ff.get("top30_prob")
    if isinstance(ff_prob, (int, float)) and ff_prob >= 0.60:
        query_parts.append("face swapping FaceForensics Deepfakes boundary blending Grad-CAM saliency")

    # Include legal & chain of custody standards
    query_parts.append("Bharatiya Sakshya Adhiniyam BSA Section 63 chain of custody SWGDE electronic evidence")

    if not query_parts:
        if verdict == "FAKE":
            query_parts.append("deepfake manipulation indicators boundary artifacts SWGDE guidelines")
        else:
            query_parts.append("digital media authentication preservation chain of custody SWGDE ENFSI")

    return " ".join(query_parts)


class SimpleForensicRetriever:
    """
    Retriever class supporting both legacy retrieval calls and
    context-aware vector search.
    """

    def __init__(self, vector_db: ForensicVectorDB | None = None) -> None:
        self.db = vector_db or get_vector_db()

    def retrieve(self, query: str, top_k: int = RAG_TOP_K) -> list[dict[str, Any]]:
        """Retrieve relevant forensic chunks using vector search."""
        return self.db.search(query, top_k=top_k)

    def retrieve_for_analysis(self, analysis: dict[str, Any], top_k: int = RAG_TOP_K) -> list[dict[str, Any]]:
        """Construct context-aware query from ML results and retrieve matching knowledge."""
        query = build_context_aware_query(analysis)
        results = self.db.search(query, top_k=top_k)
        if not results:
            verdict = analysis.get("verdict", "UNCERTAIN")
            fallback_query = f"digital evidence {verdict} chain of custody SWGDE forensic standards"
            results = self.db.search(fallback_query, top_k=top_k)
        return results
