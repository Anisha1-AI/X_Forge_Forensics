"""
Ollama LLM Writer for X-Forge Forensics RAG pipeline.

Calls a local Ollama instance to generate an AI-authored forensic narrative
paragraph that is injected into both HTML and PDF reports.

Fallback: if Ollama is unreachable or returns an error, generate_narrative()
returns None and the caller omits the narrative section — no crash, no
hallucinated content.
"""
from __future__ import annotations

import textwrap
from typing import Any

import requests

# ── Configuration ─────────────────────────────────────────────────────────────
OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:3b"
TIMEOUT_S    = 120          # generous timeout for CPU inference
MAX_TOKENS   = 512          # keep generation snappy
TEMPERATURE  = 0.3          # low temp → more factual, less creative


def _build_prompt(result: dict[str, Any], citations: list[dict]) -> str:
    """Construct the forensic expert prompt sent to Ollama."""
    verdict       = (result.get("verdict") or "UNCERTAIN").upper()
    confidence    = result.get("confidence")
    fused_score   = result.get("fused_score")
    ff            = result.get("fullface") or {}
    mo            = result.get("mouth") or {}
    av            = result.get("av") or {}
    segments      = result.get("flagged_segments") or []
    filename      = result.get("filename", "submitted media")

    # Numeric summary lines
    ff_top30 = ff.get("top30_prob")
    mo_top30 = mo.get("top30_prob")
    av_ned   = av.get("ned") if av.get("available") else None

    ff_line  = f"{ff_top30:.4f}" if isinstance(ff_top30, float) else "N/A"
    mo_line  = f"{mo_top30:.4f}" if isinstance(mo_top30, float) else "N/A"
    av_line  = f"{av_ned:.4f}"   if isinstance(av_ned, float)   else "unavailable (no speech detected)"
    conf_line = f"{confidence*100:.1f}%" if isinstance(confidence, float) else "N/A"
    fused_line = f"{fused_score:.4f}" if isinstance(fused_score, float) else "N/A"

    seg_summary = "none" if not segments else (
        f"{len(segments)} suspicious interval(s), e.g. "
        + ", ".join(
            f"{s['start_s']:.2f}s–{s['end_s']:.2f}s (peak {s['peak_prob']:.2f})"
            for s in segments[:3]
        )
    )

    # Citation titles only (do NOT pass raw text — model must not paraphrase them)
    cit_titles = "; ".join(
        f"{c.get('title','')} [{c.get('source','')}]"
        for c in citations[:3]
    ) or "none retrieved"

    prompt = textwrap.dedent(f"""
        You are a certified forensic media analyst writing an executive summary
        for a court-admissible deepfake detection report. Write 2–3 concise
        paragraphs in formal, technical English.

        RULES:
        - Do NOT invent citations or case law. Only reference evidence given below.
        - Do NOT speculate beyond the numerical evidence.
        - Do NOT use markdown formatting, headers, or bullet points.
        - Keep output under 400 words.
        - Refer to the tool as "X-Forge Forensics Multimodal Detection System".

        EVIDENCE SUMMARY:
        - Filename            : {filename}
        - System Verdict      : {verdict}
        - Fused Score         : {fused_line}  (confidence: {conf_line})
        - Full-Face Top-30%   : {ff_line}
        - Mouth-Region Top-30%: {mo_line}
        - Audio-Visual NED    : {av_line}
        - Temporal Segments   : {seg_summary}
        - Applicable Standards: {cit_titles}

        Write the executive summary now:
    """).strip()

    return prompt


class OllamaWriter:
    """Wraps the local Ollama HTTP API for forensic narrative generation."""

    def __init__(
        self,
        url: str   = OLLAMA_URL,
        model: str = OLLAMA_MODEL,
    ) -> None:
        self.url   = url
        self.model = model

    def _ping(self) -> bool:
        """Return True if Ollama is reachable."""
        try:
            r = requests.get("http://localhost:11434/api/tags", timeout=5)
            return r.ok
        except Exception:
            return False

    def generate_narrative(
        self,
        result: dict[str, Any],
        citations: list[dict],
    ) -> str | None:
        """
        Generate an AI forensic narrative paragraph.

        Returns the generated text string, or None if Ollama is offline /
        an error occurs (caller should omit the narrative section gracefully).
        """
        if not self._ping():
            print("[rag] Ollama not reachable — skipping AI narrative (fallback mode)")
            return None

        prompt = _build_prompt(result, citations)
        payload = {
            "model":  self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature":   TEMPERATURE,
                "num_predict":   MAX_TOKENS,
                "stop":          ["###", "---"],
            },
        }

        try:
            print(f"[rag] Calling Ollama ({self.model}) for forensic narrative…")
            resp = requests.post(self.url, json=payload, timeout=TIMEOUT_S)
            resp.raise_for_status()
            data = resp.json()
            narrative = (data.get("response") or "").strip()
            if not narrative:
                print("[rag] Ollama returned empty response — skipping narrative")
                return None
            print(f"[rag] Narrative generated ({len(narrative)} chars)")
            return narrative
        except requests.exceptions.Timeout:
            print("[rag] Ollama timed out — skipping AI narrative")
            return None
        except Exception as exc:
            print(f"[rag] Ollama error: {exc} — skipping AI narrative")
            return None
