"""
Compiles the complete RAG Knowledge Base and Forensic Standards into a publication-quality PDF.
"""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
)

KB_DIR = Path(r"D:\NEW_FORENISC\rag\kb")
OUTPUT_PDF = Path(r"D:\NEW_FORENISC\reports\X_Forge_Forensics_RAG_Knowledge_Base.pdf")
OUTPUT_PDF.parent.mkdir(parents=True, exist_ok=True)


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas for professional 'Page X of Y' numbering and running headers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def draw_header_footer(self, page_count):
        if self._pageNumber > 1:
            self.saveState()
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#64748b"))

            # Running Header
            self.drawString(45, 755, "X-Forge Forensics  •  RAG Knowledge Base & Reference Standards")
            self.setStrokeColor(colors.HexColor("#e2e8f0"))
            self.setLineWidth(0.5)
            self.line(45, 748, 567, 748)

            # Running Footer
            page_str = f"Page {self._pageNumber} of {page_count}"
            self.drawRightString(567, 36, page_str)
            self.drawString(45, 36, "CONFIDENTIAL  •  Digital Forensic Science & Media Authentication Reference")
            self.line(45, 46, 567, 46)
            self.restoreState()


def build_pdf():
    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=letter,
        rightMargin=45, leftMargin=45,
        topMargin=55, bottomMargin=55,
    )
    styles = getSampleStyleSheet()

    # Typography Styles
    title_style = ParagraphStyle(
        'DocTitle', parent=styles['Heading1'],
        fontSize=22, leading=26, textColor=colors.HexColor('#0f172a'),
        fontName='Helvetica-Bold', spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        'DocSub', parent=styles['Normal'],
        fontSize=11, leading=15, textColor=colors.HexColor('#475569'),
        fontName='Helvetica', spaceAfter=14,
    )
    h1_style = ParagraphStyle(
        'DocH1', parent=styles['Heading1'],
        fontSize=14, leading=18, textColor=colors.HexColor('#0f172a'),
        fontName='Helvetica-Bold', spaceBefore=16, spaceAfter=8,
        keepWithNext=True,
    )
    h2_style = ParagraphStyle(
        'DocH2', parent=styles['Heading2'],
        fontSize=11, leading=15, textColor=colors.HexColor('#1e3a5f'),
        fontName='Helvetica-Bold', spaceBefore=12, spaceAfter=6,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        'DocBody', parent=styles['BodyText'],
        fontSize=9, leading=13.5, textColor=colors.HexColor('#334155'),
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        'DocBullet', parent=styles['BodyText'],
        fontSize=9, leading=13.5, textColor=colors.HexColor('#334155'),
        leftIndent=14, firstLineIndent=-8, spaceAfter=4,
    )
    box_style = ParagraphStyle(
        'DocBox', parent=styles['Normal'],
        fontSize=8.5, leading=12, textColor=colors.HexColor('#1e3a5f'),
        backColor=colors.HexColor('#f0f9ff'), borderPadding=(8, 10, 8, 10),
        spaceAfter=10,
    )
    toc_style = ParagraphStyle(
        'DocTOC', parent=styles['Normal'],
        fontSize=9.5, leading=14, textColor=colors.HexColor('#0f172a'),
    )

    story = []

    # ── Cover Banner ──────────────────────────────────────────────────────────
    banner_data = [
        [
            Paragraph("<b>X-FORGE FORENSICS</b><br/><font size='10' color='#2563eb'><b>Retrieval-Augmented Generation (RAG) Knowledge Base</b></font>", title_style),
            Paragraph("<para align='right'><font size='8' color='#64748b'>Document Class:<br/><b>Technical Standards Compendium</b><br/>Version 6.0</font></para>", styles['Normal'])
        ]
    ]
    t_banner = Table(banner_data, colWidths=[380, 142])
    t_banner.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(t_banner)
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#2563eb')))
    story.append(Spacer(1, 10))

    intro_p = (
        "This official compendium consolidates all forensic reference standards, diagnostic protocols, "
        "machine learning explainability guidelines, and legal admissibility provisions indexed within the "
        "X-Forge Forensics Retrieval-Augmented Generation (RAG) knowledge engine. Used by Llama 3.2 for "
        "automated, court-admissible natural-language report synthesis."
    )
    story.append(Paragraph(intro_p, subtitle_style))

    # Knowledge Architecture Overview Box
    arch_box = (
        "<b>RAG Knowledge Architecture Overview:</b><br/>"
        "• <b>Total Indexed Semantic Chunks:</b> 28 discrete forensic sections across 8 domains.<br/>"
        "• <b>Vector Space Engine:</b> Sublinear TF-IDF + Cosine Similarity Matrix with bi-gram sensitivity.<br/>"
        "• <b>Context-Aware Filtering:</b> Direct metric-to-topic query construction from ML logits (Wav2Lip, AV-NED, BiLSTM).<br/>"
        "• <b>Statutory Compliance:</b> Bharatiya Sakshya Adhiniyam (BSA 2023) Sec 63 & SWGDE/ENFSI SOPs."
    )
    story.append(Paragraph(arch_box, box_style))
    story.append(Spacer(1, 8))

    # ── Table of Contents ─────────────────────────────────────────────────────
    story.append(Paragraph("<b>Table of Contents & Domain Directory</b>", h2_style))
    kb_files = [
        ("1. Digital Evidence, Acquisition & Chain of Custody", "digital_forensics.md"),
        ("2. Image & Video Forensic Examination", "image_video_forensics.md"),
        ("3. Audio Forensics & Audio-Visual Synchronization", "audio_forensics.md"),
        ("4. Deepfakes, Generative Synthesis & Perioral Manipulation", "deepfakes_and_synthesis.md"),
        ("5. Machine Learning Architectures & Explainable AI (XAI)", "machine_learning_xai.md"),
        ("6. Benchmark Datasets & Multi-Domain Evaluation Protocol", "datasets_and_benchmarks.md"),
        ("7. Legal Framework, Evidence Admissibility (BSA 2023 / IT Act)", "legal_framework_and_standards.md"),
        ("8. Core SWGDE & ENFSI Digital Video Standards", "forensic_standards.md"),
    ]

    toc_rows = [["Section / Domain Title", "Source Markdown File", "Indexed ID"]]
    for idx, (title, filename) in enumerate(kb_files, start=1):
        toc_rows.append([title, filename, f"KB_DOM_{idx:02d}"])

    t_toc = Table(toc_rows, colWidths=[280, 160, 82])
    t_toc.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f1f5f9')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#1e293b')),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
        ('PADDING', (0, 0), (-1, -1), 4.5),
    ]))
    story.append(t_toc)
    story.append(Spacer(1, 14))
    story.append(PageBreak())

    # ── Parse and Format Each Markdown File ───────────────────────────────────
    for section_num, (sec_title, filename) in enumerate(kb_files, start=1):
        fpath = KB_DIR / filename
        if not fpath.exists():
            continue

        raw_text = fpath.read_text(encoding="utf-8")

        # Chapter Header
        story.append(Paragraph(f"<b>SECTION {section_num}: {sec_title.upper()}</b>", h1_style))
        story.append(Paragraph(f"<font color='#64748b'>Source: <code>{filename}</code> &bull; RAG Domain ID: KB_DOM_{section_num:02d}</font>", subtitle_style))
        story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor('#94a3b8')))
        story.append(Spacer(1, 6))

        # Split into blocks by ##
        subsections = re.split(r"\n(?=##\s+)", raw_text)
        for sub in subsections:
            sub = sub.strip()
            if not sub:
                continue

            lines = sub.splitlines()
            first_line = lines[0].replace("#", "").strip()

            # If subsection header
            if lines[0].startswith("##"):
                story.append(Paragraph(f"<b>{first_line}</b>", h2_style))
                content_lines = lines[1:]
            elif lines[0].startswith("#"):
                # Top level header already handled
                content_lines = lines[1:]
            else:
                content_lines = lines

            para_accum = []
            for line in content_lines:
                line_str = line.strip()
                if not line_str:
                    if para_accum:
                        story.append(Paragraph(" ".join(para_accum), body_style))
                        para_accum = []
                    continue

                # Bullet points
                if line_str.startswith("- ") or line_str.startswith("* "):
                    if para_accum:
                        story.append(Paragraph(" ".join(para_accum), body_style))
                        para_accum = []
                    bullet_text = line_str[2:].strip()
                    # Bold markdown to HTML <b>
                    bullet_text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", bullet_text)
                    story.append(Paragraph(f"&bull; {bullet_text}", bullet_style))
                else:
                    clean_line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line_str)
                    para_accum.append(clean_line)

            if para_accum:
                story.append(Paragraph(" ".join(para_accum), body_style))
                para_accum = []

            story.append(Spacer(1, 6))

        story.append(Spacer(1, 10))

    # Build PDF
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF successfully generated at: {OUTPUT_PDF} ({OUTPUT_PDF.stat().st_size} bytes)")
    return OUTPUT_PDF


if __name__ == "__main__":
    build_pdf()
