"""
Forensic Report Engine for Phase 7 & Multi-Domain System.
Generates self-contained HTML reports and professional forensic PDFs using ReportLab.
Grounded in structured model evidence JSON and retrieved forensic guidelines.
"""
from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

from jinja2 import Template
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable, Image, KeepTogether, PageBreak,
    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from rag.report_engine import generate_structured_report

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Digital Forensic Analysis Report - {{ report.case_id }}</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 30px; color: #1e293b; background-color: #f8fafc; line-height: 1.6; }
  .container { max-width: 920px; margin: 0 auto; background: white; padding: 40px; border-radius: 8px; box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1); }
  h1 { color: #0f172a; margin-top: 0; font-size: 24px; border-bottom: 2px solid #e2e8f0; padding-bottom: 12px; }
  h2 { color: #1e293b; font-size: 16px; margin-top: 26px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; text-transform: uppercase; letter-spacing: 0.04em; }
  .badge { display: inline-block; padding: 6px 16px; border-radius: 9999px; font-weight: bold; font-size: 13px; text-transform: uppercase; }
  .badge-fake { background-color: #fee2e2; color: #991b1b; border: 1px solid #f87171; }
  .badge-real { background-color: #dcfce7; color: #166534; border: 1px solid #4ade80; }
  .badge-uncertain { background-color: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
  .status-pill { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; text-transform: uppercase; margin-left: 6px; }
  .status-ok { background-color: #dcfce7; color: #166534; }
  .status-warn { background-color: #fef3c7; color: #92400e; }
  table { width: 100%; border-collapse: collapse; margin-top: 12px; margin-bottom: 16px; font-size: 13px; }
  th, td { text-align: left; padding: 9px 12px; border: 1px solid #e2e8f0; }
  th { background-color: #f1f5f9; color: #475569; font-weight: 600; }
  .metadata-box { background-color: #f8fafc; border-left: 4px solid #3b82f6; padding: 12px 16px; margin: 14px 0; font-family: monospace; font-size: 12px; word-break: break-all; }
  .source-card { background-color: #f0fdf4; border: 1px solid #bbf7d0; border-left: 4px solid #22c55e; padding: 12px 16px; margin: 10px 0; font-size: 13px; border-radius: 0 4px 4px 0; }
  .source-card .src-header { font-weight: bold; color: #166534; margin-bottom: 4px; }
  .source-card .src-meta { font-size: 11px; color: #15803d; margin-bottom: 6px; }
  .narrative-box { background-color: #eff6ff; border-left: 4px solid #3b82f6; padding: 16px 20px; margin: 18px 0; font-size: 14px; color: #1e3a5f; line-height: 1.7; border-radius: 0 6px 6px 0; }
  .narrative-box .narrative-label { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #3b82f6; margin-bottom: 8px; }
  .disclaimer-box { background-color: #f8fafc; border-left: 4px solid #94a3b8; padding: 12px 16px; font-size: 12px; color: #64748b; margin-top: 24px; }
  .footer { margin-top: 36px; padding-top: 14px; border-top: 1px solid #e2e8f0; font-size: 11px; color: #64748b; text-align: center; }
</style>
</head>
<body>
<div class="container">
  <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #e2e8f0; padding-bottom: 12px;">
    <div>
      <h1 style="margin: 0; border: none; padding: 0;">Digital Forensic Analysis Report</h1>
      <div style="font-size: 12px; color: #64748b; margin-top: 4px;">X-Forge Forensics &bull; Multimodal Authentication System</div>
    </div>
    <div style="text-align: right;">
      <span class="badge {% if report.verdict == 'FAKE' %}badge-fake{% elif report.verdict == 'REAL' %}badge-real{% else %}badge-uncertain{% endif %}">
        Verdict: {{ report.prediction }}
      </span>
      <div style="font-size: 11px; color: #64748b; margin-top: 4px;">
        Pipeline Status:
        <span class="status-pill {% if report.generation.level == 'LEVEL_1' %}status-ok{% else %}status-warn{% endif %}">
          {{ report.generation.level }}
        </span>
      </div>
    </div>
  </div>

  <p style="font-size: 12px; color: #64748b; margin-top: 10px;">
    <strong>Generated At:</strong> {{ report.generated_at }} &bull;
    <strong>RAG Status:</strong> {{ report.generation.rag_status }} &bull;
    <strong>LLM Engine:</strong> {{ report.generation.llm_model }} ({{ report.generation.llm_status }})
  </p>

  <h2>1. Executive Summary</h2>
  <div class="narrative-box">
    <div class="narrative-label">&#x1F916; AI-Synthesized Forensic Summary</div>
    <p>{{ report.summary or "Summary not available." }}</p>
  </div>

  <h2>2. Evidence Information</h2>
  <div class="metadata-box">
    <strong>Case Identifier:</strong> {{ report.case_information.case_id }}<br>
    <strong>Target File Name:</strong> {{ report.case_information.file_name }}<br>
    <strong>File Format/Type:</strong> {{ report.case_information.file_type }}<br>
    <strong>SHA-256 Checksum:</strong> {{ report.case_information.file_hash }}<br>
    <strong>Preservation Ingestion Time:</strong> {{ report.case_information.ingested_at }}<br>
    <strong>System Release:</strong> {{ report.case_information.api_version }}
  </div>

  <h2>3. Methodology</h2>
  <p style="font-size: 13px;">{{ report.methodology or "Media analyzed through multi-stage deep learning pipeline (MTCNN, EfficientNet-B0, BiLSTM, Auto-AVSR Conformer, and Grad-CAM explainability)." }}</p>

  <h2>4. Model Findings</h2>
  <table>
    <tr>
      <th>Diagnostic Stream</th>
      <th>Metric</th>
      <th>Calculated Score</th>
      <th>Technical Interpretation</th>
    </tr>
    <tr>
      <td><strong>Full-Face Visual</strong></td>
      <td>Top-30% Fake Prob</td>
      <td>{{ "%.4f"|format(report.model_analysis.video_score) if report.model_analysis.video_score is not none else 'N/A' }}</td>
      <td>{{ report.evidence.sample_counts.faces_evaluated }} faces detected across {{ report.evidence.sample_counts.frames_analyzed }} sampled frames</td>
    </tr>
    <tr>
      <td><strong>Mouth Specialist</strong></td>
      <td>Top-30% Fake Prob</td>
      <td>{{ "%.4f"|format(report.model_analysis.mouth_score) if report.model_analysis.mouth_score is not none else 'N/A' }}</td>
      <td>High-sensitivity perioral boundary tracking (192x192 ROI)</td>
    </tr>
    <tr>
      <td><strong>Audio-Visual Sync</strong></td>
      <td>Normalized Edit Distance (NED)</td>
      <td>{{ "%.4f"|format(report.model_analysis.audio_ned_score) if report.model_analysis.audio_ned_score is not none else 'N/A' }}</td>
      <td>{% if report.evidence.audio_anomalies.available %}Auto-AVSR lip reading vs Whisper speech transcription{% else %}Unavailable / No speech track{% endif %}</td>
    </tr>
    <tr style="background-color: #f8fafc; font-weight: bold;">
      <td><strong>Fused Multimodal Score</strong></td>
      <td>Weighted Logit / Score</td>
      <td>{{ "%.4f"|format(report.model_analysis.fused_score) }}</td>
      <td>Authoritative Model Confidence: {{ "%.1f"|format(report.model_confidence * 100) }}%</td>
    </tr>
  </table>

  {% if report.evidence.temporal_anomalies %}
  <h2>5. Flagged Suspicious Temporal Segments</h2>
  <table>
    <tr>
      <th>Start (s)</th>
      <th>End (s)</th>
      <th>Duration (s)</th>
      <th>Mean Prob</th>
      <th>Peak Prob</th>
      <th>Peak Timestamp</th>
    </tr>
    {% for seg in report.evidence.temporal_anomalies %}
    <tr>
      <td>{{ seg.start_s }}</td>
      <td>{{ seg.end_s }}</td>
      <td>{{ "%.2f"|format(seg.end_s - seg.start_s) }}</td>
      <td>{{ seg.mean_prob }}</td>
      <td>{{ seg.peak_prob }}</td>
      <td>{{ seg.peak_time_s }}s</td>
    </tr>
    {% endfor %}
  </table>
  {% endif %}

  <h2>6. Forensic Indicators</h2>
  <p style="font-size: 13px;">{{ report.forensic_indicators or "Analysis indicated manipulation characteristics consistent with automated model detections." }}</p>

  <h2>7. Visual Evidence (Grad-CAM & Kinematics)</h2>
  <p style="font-size: 13px;">{{ report.visual_evidence or "Visual explainability saliency maps highlight convolutional regions that contributed to the model decision." }}</p>

  <h2>8. RAG-Based Forensic Interpretation</h2>
  <p style="font-size: 13px;">{{ report.rag_interpretation or "Grounded interpretation derived from retrieved forensic guidelines and technical documentation." }}</p>

  <h2>9. Limitations & Evidentiary Disclaimer</h2>
  <div class="disclaimer-box">
    <strong>Forensic Caveat:</strong> {{ report.limitations or "This automated assessment provides statistical anomaly indicators. Automated classifications must be corroborated by certified examiners under SWGDE and BSA guidelines before court admission." }}
  </div>

  <h2>10. Conclusion</h2>
  <p style="font-size: 13px; font-weight: 500;">{{ report.conclusion or "Automated analysis concluded with the above findings." }}</p>

  <h2>11. Grounded Knowledge Sources</h2>
  {% if report.sources %}
    {% for s in report.sources %}
    <div class="source-card">
      <div class="src-header">[{{ loop.index }}] {{ s.title }}</div>
      <div class="src-meta">Source Document: {{ s.source }} &bull; Document ID: {{ s.document_id }} &bull; Relevance Score: {{ "%.4f"|format(s.score) }}</div>
      <div style="font-size: 12px; color: #1e3a5f;">{{ s.content }}</div>
    </div>
    {% endfor %}
  {% else %}
    <p style="font-size: 13px; color: #64748b;">No external forensic knowledge sources retrieved.</p>
  {% endif %}

  <div class="footer">
    X-Forge Forensics System &bull; Digital Media Authentication Engine &bull; Confidential Forensic Record
  </div>
</div>
</body>
</html>
"""


def generate_html_report(result_dict: dict[str, Any], output_path: Path) -> Path:
    """Generate comprehensive self-contained HTML forensic report."""
    case_id = result_dict.get("job_id")
    report = generate_structured_report(result_dict, case_id=case_id)

    template = Template(HTML_TEMPLATE)
    rendered = template.render(
        report=report,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    return output_path


def _safe_str(val: Any, default: str = "") -> str:
    if val is None:
        return default
    if isinstance(val, list):
        return "\n".join(str(x) for x in val)
    if isinstance(val, dict):
        return "\n".join(f"{k}: {v}" for k, v in val.items())
    s = str(val).strip()
    return s if s else default


def generate_pdf_report(result_dict: dict[str, Any], output_path: Path, gradcam_images: list[Path] | None = None) -> Path:
    """Generate professional PDF forensic report using ReportLab."""
    case_id = result_dict.get("job_id")
    report = generate_structured_report(result_dict, case_id=case_id)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        rightMargin=40, leftMargin=40,
        topMargin=40, bottomMargin=40,
    )
    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle('RepTitle', parent=styles['Heading1'], fontSize=16, leading=20, textColor=colors.HexColor('#0f172a'))
    h2_style = ParagraphStyle('RepH2', parent=styles['Heading2'], fontSize=11, leading=14, textColor=colors.HexColor('#1e293b'), spaceBefore=10, spaceAfter=4)
    body_style = ParagraphStyle('RepBody', parent=styles['BodyText'], fontSize=8.5, leading=12, textColor=colors.HexColor('#334155'))
    meta_style = ParagraphStyle('RepMeta', parent=styles['BodyText'], fontSize=8, leading=11, fontName='Courier', textColor=colors.HexColor('#0f172a'))
    ai_box_style = ParagraphStyle('AiBox', parent=styles['BodyText'], fontSize=8.5, leading=12, textColor=colors.HexColor('#1e3a5f'), backColor=colors.HexColor('#eff6ff'), borderPadding=6)

    elements = []

    # Title & Verdict Banner
    verdict = report.get("verdict", "UNCERTAIN")
    v_color = '#991b1b' if verdict == 'FAKE' else ('#166534' if verdict == 'REAL' else '#92400e')
    v_bg = '#fee2e2' if verdict == 'FAKE' else ('#dcfce7' if verdict == 'REAL' else '#fef3c7')

    banner_data = [
        [
            Paragraph("<b>DIGITAL FORENSIC ANALYSIS REPORT</b><br/><font size='8' color='#64748b'>X-Forge Forensics Media Authentication</font>", title_style),
            Paragraph(f"<para align='center'><font color='{v_color}'><b>VERDICT: {report.get('prediction', verdict)}</b></font><br/><font size='7' color='#64748b'>Conf: {(report.get('model_confidence', 0)*100):.1f}%</font></para>",
                      ParagraphStyle('VBadge', parent=styles['Normal'], fontSize=10, leading=12))
        ]
    ]
    t_banner = Table(banner_data, colWidths=[370, 160])
    t_banner.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('BACKGROUND', (1, 0), (1, 0), colors.HexColor(v_bg)),
        ('BOX', (1, 0), (1, 0), 1, colors.HexColor(v_color)),
        ('PADDING', (1, 0), (1, 0), 6),
    ]))
    elements.append(t_banner)
    elements.append(Spacer(1, 8))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#cbd5e1')))
    elements.append(Spacer(1, 6))

    # 1. Executive Summary
    elements.append(Paragraph("<b>1. Executive Summary</b>", h2_style))
    summary_text = _safe_str(report.get("summary"), "Automated analysis completed.")
    elements.append(Paragraph(summary_text, ai_box_style))
    elements.append(Spacer(1, 6))

    # 2. Evidence Info
    elements.append(Paragraph("<b>2. Evidence Information</b>", h2_style))
    c_info = report.get("case_information", {})
    meta_text = (
        f"<b>Target File:</b> {c_info.get('file_name')}<br/>"
        f"<b>SHA-256 Hash:</b> {c_info.get('file_hash')}<br/>"
        f"<b>Ingestion Time:</b> {c_info.get('ingested_at')}<br/>"
        f"<b>Pipeline Status:</b> {report.get('generation', {}).get('level')} (RAG: {report.get('generation', {}).get('rag_status')}, LLM: {report.get('generation', {}).get('llm_status')})"
    )
    t_meta = Table([[Paragraph(meta_text, meta_style)]], colWidths=[530])
    t_meta.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#94a3b8')),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    elements.append(t_meta)
    elements.append(Spacer(1, 8))

    # 3. Model Findings Table
    elements.append(Paragraph("<b>3. Model Diagnostic Findings</b>", h2_style))
    m_info = report.get("model_analysis", {})
    e_info = report.get("evidence", {})
    sc_info = e_info.get("sample_counts", {})

    findings_data = [
        ["Modality Stream", "Metric", "Score", "Technical Interpretation"],
        [
            "Full-Face Visual",
            "Top-30% Prob",
            f"{m_info.get('video_score', 0):.4f}",
            f"{sc_info.get('faces_evaluated', 0)} faces / {sc_info.get('frames_analyzed', 0)} frames",
        ],
        [
            "Mouth Specialist",
            "Top-30% Prob",
            f"{m_info.get('mouth_score', 0):.4f}",
            "Perioral landmark boundary tracking (192x192 ROI)",
        ],
        [
            "Audio-Visual (AVSR)",
            "Edit Distance (NED)",
            f"{m_info.get('audio_ned_score', 0):.4f}" if m_info.get('audio_ned_score') is not None else "N/A",
            "Auto-AVSR lip reading vs Whisper acoustic speech" if e_info.get('audio_anomalies', {}).get('available') else "Unavailable",
        ],
        [
            "Fused Multimodal",
            "Weighted Score",
            f"{m_info.get('fused_score', 0):.4f}",
            f"Confidence: {(report.get('model_confidence', 0) * 100):.1f}%",
        ],
    ]
    t_findings = Table(findings_data, colWidths=[120, 95, 75, 240])
    t_findings.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f1f5f9')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#1e293b')),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 7.5),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
        ('BACKGROUND', (0, 4), (-1, 4), colors.HexColor('#f8fafc')),
        ('FONTNAME', (0, 4), (-1, 4), 'Helvetica-Bold'),
        ('PADDING', (0, 0), (-1, -1), 4),
    ]))
    elements.append(t_findings)
    elements.append(Spacer(1, 8))

    # 4. Grad-CAM Evidence
    if gradcam_images:
        elements.append(Paragraph("<b>4. Visual Explainability (Grad-CAM Heatmaps)</b>", h2_style))
        img_row = []
        for p in gradcam_images[:3]:
            if p.exists():
                img_row.append(Image(str(p), width=160, height=160))
        if img_row:
            t_imgs = Table([img_row])
            t_imgs.setStyle(TableStyle([('ALIGN', (0, 0), (-1, -1), 'CENTER'), ('PADDING', (0, 0), (-1, -1), 4)]))
            elements.append(t_imgs)
            elements.append(Spacer(1, 8))

    # 5. Forensic Indicators & Interpretation
    elements.append(Paragraph("<b>5. Forensic Indicators & Grounded Interpretation</b>", h2_style))
    interp_text = _safe_str(report.get("rag_interpretation") or report.get("forensic_indicators"), "Forensic interpretation provided above.")
    elements.append(Paragraph(interp_text, body_style))
    elements.append(Spacer(1, 6))

    # 6. Limitations & Disclaimer
    elements.append(Paragraph("<b>6. Limitations & Judicial Disclaimer</b>", h2_style))
    lim_text = _safe_str(report.get("limitations"), "Automated classifications represent investigative leads under SWGDE/BSA guidelines.")
    elements.append(Paragraph(f"<i>{lim_text}</i>", ParagraphStyle('RepDisc', parent=styles['Italic'], fontSize=7.5, leading=10, textColor=colors.HexColor('#64748b'))))
    elements.append(Spacer(1, 8))

    # 7. Grounded Sources
    sources = report.get("sources", [])
    if sources:
        elements.append(Paragraph("<b>7. Grounded Knowledge Sources</b>", h2_style))
        for idx, s in enumerate(sources[:3], start=1):
            s_content = _safe_str(s.get('content', ''))[:180]
            s_text = f"<b>[{idx}] {s.get('title')} ({s.get('source')}):</b> {s_content}..."
            elements.append(Paragraph(s_text, body_style))
            elements.append(Spacer(1, 3))

    doc.build(elements)
    return output_path
