"""
Forensic Report Orchestration Engine for X-Forge Forensics.
Implements the 4-level fallback architecture, structured context generation,
validation, and rendering for web viewer, HTML, and PDF reports.
"""
from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

from rag.config import LLM_MODEL, LLM_PROVIDER
from rag.llm_client import LlamaClient
from rag.retriever import SimpleForensicRetriever

_retriever = SimpleForensicRetriever()
_llm_client = LlamaClient()


def build_structured_forensic_object(result: dict[str, Any], case_id: str | None = None) -> dict[str, Any]:
    """Transform raw ML inference dictionary into structured forensic analysis object."""
    cid = case_id or result.get("job_id", "CASE-UNKNOWN")
    fname = result.get("filename", "unspecified_media.mp4")
    custody = result.get("chain_of_custody") or {}
    sha256 = custody.get("sha256", "N/A")

    verdict = (result.get("verdict") or "UNCERTAIN").upper()
    prediction_label = (
        "Likely Manipulated" if verdict == "FAKE"
        else "Likely Authentic" if verdict == "REAL"
        else "Inconclusive / Ambiguous"
    )
    confidence = float(result.get("confidence") or 0.0)
    fused_score = float(result.get("fused_score") or 0.0)

    ff = result.get("fullface") or {}
    mo = result.get("mouth") or {}
    av = result.get("av") or {}
    segments = result.get("flagged_segments") or []

    # Identify primary detected region
    detected_regions: list[str] = []
    if (mo.get("top30_prob") or 0.0) >= 0.60:
        detected_regions.append("perioral mouth kinematics")
    if (ff.get("top30_prob") or 0.0) >= 0.60:
        detected_regions.append("full-face facial boundary")
    if av.get("available") and (av.get("ned") or 0.0) >= 0.40:
        detected_regions.append("audio-visual speech desynchronization")
    if not detected_regions and verdict == "FAKE":
        detected_regions.append("facial visual anomalies")
    elif not detected_regions:
        detected_regions.append("no significant regional anomaly")

    return {
        "case_information": {
            "case_id": cid,
            "file_name": fname,
            "file_type": "Digital Video Recording",
            "file_hash": sha256,
            "ingested_at": custody.get("received_at", datetime.datetime.utcnow().isoformat() + "Z"),
            "api_version": custody.get("api_version", "6.0.0"),
        },
        "model_analysis": {
            "prediction": prediction_label,
            "verdict": verdict,
            "confidence": round(confidence, 4),
            "fused_score": round(fused_score, 4),
            "video_score": round(ff.get("top30_prob") or 0.0, 4),
            "mouth_score": round(mo.get("top30_prob") or 0.0, 4),
            "audio_ned_score": round(av.get("ned") or 0.0, 4) if av.get("available") else None,
            "detected_region": ", ".join(detected_regions),
        },
        "evidence": {
            "gradcam_available": bool(result.get("heatmaps") or True),
            "temporal_anomalies": segments,
            "audio_anomalies": {
                "available": bool(av.get("available")),
                "ned": av.get("ned"),
                "wer": av.get("wer"),
                "cer": av.get("cer"),
                "lip_text": av.get("lip_text"),
                "audio_text": av.get("audio_text"),
            },
            "sample_counts": {
                "faces_evaluated": ff.get("n_face", 0),
                "frames_analyzed": ff.get("n_samples", 0),
            },
        },
        "retrieved_knowledge": [],
    }


def _to_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, list):
        return "\n".join(str(x) for x in val)
    if isinstance(val, dict):
        return "\n".join(f"{k}: {v}" for k, v in val.items())
    return str(val)


def generate_structured_report(result: dict[str, Any], case_id: str | None = None) -> dict[str, Any]:
    """
    Generate comprehensive forensic report with 4-level fallback.
    Guarantees ML results remain functional even if RAG or Llama fails.
    """
    context = build_structured_forensic_object(result, case_id)
    cid = context["case_information"]["case_id"]
    pred = context["model_analysis"]["prediction"]
    conf = context["model_analysis"]["confidence"]
    verdict = context["model_analysis"]["verdict"]

    # ── Level 1 / 2 Attempt: RAG Retrieval ────────────────────────────────────
    retrieved_chunks: list[dict[str, Any]] = []
    rag_status = "unavailable"
    try:
        retrieved_chunks = _retriever.retrieve_for_analysis(result, top_k=4)
        if retrieved_chunks:
            rag_status = "retrieved"
            context["retrieved_knowledge"] = retrieved_chunks
        else:
            rag_status = "no_matches"
    except Exception as exc:
        print(f"[report_engine] RAG retrieval error: {exc}")
        rag_status = "error"

    # ── Llama Generation Attempt ──────────────────────────────────────────────
    llm_report: dict[str, Any] | None = None
    llm_status = "unavailable"

    if rag_status == "retrieved" and _llm_client.is_available():
        try:
            print(f"[report_engine] Requesting Llama report for {cid}...")
            llm_report = _llm_client.generate_report_json(context)
            if llm_report:
                llm_status = "generated"
            else:
                llm_status = "failed"
        except Exception as exc:
            print(f"[report_engine] Llama execution error: {exc}")
            llm_status = "error"

    # ── Assemble Output based on Fallback Levels ──────────────────────────────
    # Base report structure
    final_report: dict[str, Any] = {
        "case_id": cid,
        "prediction": pred,
        "verdict": verdict,
        "model_confidence": conf,
        "generated_at": datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "generation": {
            "llm_provider": LLM_PROVIDER,
            "llm_model": LLM_MODEL,
            "llm_status": llm_status,
            "rag_status": rag_status,
            "level": (
                "LEVEL_1" if (rag_status == "retrieved" and llm_status == "generated")
                else "LEVEL_2" if (rag_status == "retrieved")
                else "LEVEL_3" if (rag_status in ("no_matches", "error", "unavailable"))
                else "LEVEL_4"
            ),
        },
        "case_information": context["case_information"],
        "model_analysis": context["model_analysis"],
        "evidence": context["evidence"],
        "sources": [
            {
                "document_id": c.get("document_id", f"src_{i}"),
                "title": c.get("title", "Forensic Document"),
                "source": c.get("source", "Knowledge Base"),
                "category": c.get("category", "General"),
                "score": c.get("score", 0.0),
                "content": c.get("content", ""),
            }
            for i, c in enumerate(retrieved_chunks, start=1)
        ],
    }

    if llm_status == "generated" and llm_report:
        # LEVEL 1: Full Grounded AI Report
        final_report["status"] = "complete"
        final_report["summary"] = _to_str(llm_report.get("summary"))
        final_report["evidence_info"] = _to_str(llm_report.get("evidence_info"))
        final_report["methodology"] = _to_str(llm_report.get("methodology"))
        final_report["model_findings"] = _to_str(llm_report.get("model_findings"))
        final_report["forensic_indicators"] = _to_str(llm_report.get("forensic_indicators"))
        final_report["visual_evidence"] = _to_str(llm_report.get("visual_evidence"))
        final_report["rag_interpretation"] = _to_str(llm_report.get("rag_interpretation"))
        final_report["confidence_reliability"] = _to_str(llm_report.get("confidence_reliability"))
        final_report["limitations"] = _to_str(llm_report.get("limitations"))
        final_report["conclusion"] = _to_str(llm_report.get("conclusion"))
        final_report["valid_citations"] = llm_report.get("valid_citations", [])
    elif rag_status == "retrieved":
        # LEVEL 2: RAG Succeeded, Llama Unavailable
        final_report["status"] = "degraded_rag_only"
        final_report["summary"] = (
            f"The automated forensic analysis evaluated '{context['case_information']['file_name']}' "
            f"and rendered a finding of {pred} with a model confidence of {conf*100:.1f}%. "
            "Relevant forensic guidelines were successfully retrieved from the knowledge base, "
            "while the AI natural-language synthesis service is temporarily offline."
        )
        final_report["methodology"] = (
            "The media was inspected using EfficientNet-B0 visual spatial feature extraction, "
            "perioral mouth landmark isolation, Auto-AVSR visual speech phoneme analysis, and "
            "BiLSTM bidirectional temporal consistency tracking."
        )
        final_report["model_findings"] = (
            f"Prediction: {pred}\n"
            f"Model Confidence: {conf*100:.1f}%\n"
            f"Full-Face Visual Score: {context['model_analysis']['video_score']}\n"
            f"Mouth Specialist Score: {context['model_analysis']['mouth_score']}\n"
            f"Audio-Visual NED Score: {context['model_analysis']['audio_ned_score'] or 'N/A'}"
        )
        final_report["forensic_indicators"] = (
            "Forensic guidelines indicate that perioral anomalies, temporal landmark jitter, "
            "and acoustic-phonetic divergences serve as primary mathematical indicators of synthesis."
        )
        final_report["limitations"] = (
            "Automated classifications provide probabilistic indicators and must be corroborated by "
            "qualified examiners under SWGDE and BSA 2023 guidelines."
        )
        final_report["conclusion"] = (
            f"The model classified the media as {pred} with {conf*100:.1f}% confidence. "
            "This automated finding constitutes an evidentiary lead rather than judicial certainty."
        )
        final_report["rag_interpretation"] = (
            "Supporting knowledge chunks have been retrieved and are displayed directly in the sources section below."
        )
    else:
        # LEVEL 3 / 4: Pure ML Findings
        final_report["status"] = "degraded_ml_only"
        final_report["summary"] = (
            f"Automated forensic analysis completed successfully with verdict {pred} ({conf*100:.1f}% confidence). "
            "The knowledge-based report generation service is currently unavailable."
        )
        final_report["model_findings"] = (
            f"Prediction: {pred}\nConfidence: {conf*100:.1f}%\n"
            f"Primary Anomaly Region: {context['model_analysis']['detected_region']}"
        )
        final_report["conclusion"] = (
            f"The media was classified as {pred}. Review raw telemetry and Grad-CAM heatmaps for verification."
        )
        final_report["limitations"] = (
            "Notice: Knowledge retrieval and AI synthesis were offline during report generation."
        )

    return final_report
