"""
Generates a clean, simple, and modern 16:9 widescreen PowerPoint presentation (.pptx)
for the X-Forge Forensics project using python-pptx.
Embeds high-resolution visual plots, clean stat callouts, card layouts, and subtle styling.
"""
from __future__ import annotations

from pathlib import Path
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

# Paths
PLOTS_DIR = Path(r"D:\NEW_FORENISC\reports\plots")
OUTPUT_PPTX = Path(r"D:\NEW_FORENISC\reports\X_Forge_Forensics_Presentation.pptx")
OUTPUT_PPTX.parent.mkdir(parents=True, exist_ok=True)

# ── Color Palette (Modern, Clean, Simple) ────────────────────────────────────
CLR_BG = RGBColor(248, 250, 252)        # Light Slate / Off-white (#F8FAFC)
CLR_CARD_BG = RGBColor(255, 255, 255)   # Pure White (#FFFFFF)
CLR_CARD_BORDER = RGBColor(226, 232, 240)# Line (#E2E8F0)
CLR_PRIMARY = RGBColor(15, 23, 42)      # Deep Slate (#0F172A)
CLR_BODY = RGBColor(51, 65, 85)         # Body Text (#334155)
CLR_MUTED = RGBColor(100, 116, 139)     # Muted / Caption (#64748B)
CLR_ACCENT = RGBColor(37, 99, 235)      # Royal Blue (#2563EB)
CLR_GREEN = RGBColor(22, 163, 74)       # Emerald (#16A34A)
CLR_CALLOUT_BG = RGBColor(239, 246, 255)# Light Blue (#EFF6FF)
CLR_CALLOUT_BORDER = RGBColor(191, 219, 254) # Blue Border (#BFDBFE)


class ModernPresentationBuilder:
    def __init__(self):
        self.prs = Presentation()
        # Set 16:9 Widescreen dimensions
        self.prs.slide_width = Inches(13.333)
        self.prs.slide_height = Inches(7.5)
        self.blank_layout = self.prs.slide_layouts[6]  # blank slide

    def _set_slide_bg(self, slide, color=CLR_BG):
        """Set solid background color for the slide."""
        bg = slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = color

    def _add_header(self, slide, category: str, title: str, subtitle: str = ""):
        """Add modern, clean category tag, title, and subtitle."""
        # Category Tag (small, uppercase blue)
        cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.45), Inches(11.5), Inches(0.35))
        tf_cat = cat_box.text_frame
        tf_cat.word_wrap = True
        tf_cat.margin_left = tf_cat.margin_right = tf_cat.margin_top = tf_cat.margin_bottom = 0
        p_cat = tf_cat.paragraphs[0]
        p_cat.text = category.upper()
        p_cat.font.name = "Segoe UI"
        p_cat.font.size = Pt(10)
        p_cat.font.bold = True
        p_cat.font.color.rgb = CLR_ACCENT

        # Slide Title
        title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.75), Inches(11.5), Inches(0.6))
        tf_title = title_box.text_frame
        tf_title.word_wrap = True
        tf_title.margin_left = tf_title.margin_right = tf_title.margin_top = tf_title.margin_bottom = 0
        p_title = tf_title.paragraphs[0]
        p_title.text = title
        p_title.font.name = "Segoe UI"
        p_title.font.size = Pt(22)
        p_title.font.bold = True
        p_title.font.color.rgb = CLR_PRIMARY

        # Optional Subtitle
        if subtitle:
            sub_box = slide.shapes.add_textbox(Inches(0.8), Inches(1.35), Inches(11.5), Inches(0.35))
            tf_sub = sub_box.text_frame
            tf_sub.word_wrap = True
            tf_sub.margin_left = tf_sub.margin_right = tf_sub.margin_top = tf_sub.margin_bottom = 0
            p_sub = tf_sub.paragraphs[0]
            p_sub.text = subtitle
            p_sub.font.name = "Segoe UI"
            p_sub.font.size = Pt(11)
            p_sub.font.color.rgb = CLR_MUTED

    def _add_card(self, slide, left, top, width, height, bg_color=CLR_CARD_BG, border_color=CLR_CARD_BORDER):
        """Add a rounded rectangle container card."""
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        shape.fill.solid()
        shape.fill.fore_color.rgb = bg_color
        shape.line.color.rgb = border_color
        shape.line.width = Pt(1)
        return shape

    def _add_callout(self, slide, text: str, left=Inches(0.8), top=Inches(6.45), width=Inches(11.733), height=Inches(0.65)):
        """Add a sleek bottom callout banner with key takeaway."""
        self._add_card(slide, left, top, width, height, bg_color=CLR_CALLOUT_BG, border_color=CLR_CALLOUT_BORDER)
        box = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.12), width - Inches(0.4), height - Inches(0.2))
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = "KEY TAKEAWAY: " + text
        p.font.name = "Segoe UI"
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = CLR_ACCENT

    # ── Slide 1: Title Slide ──────────────────────────────────────────────────
    def create_title_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide, CLR_PRIMARY)

        # Decorative subtle accent line
        line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.8), Inches(1.2), Inches(0.08))
        line.fill.solid()
        line.fill.fore_color.rgb = CLR_ACCENT
        line.line.fill.background()

        # Project Brand
        box = slide.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.5), Inches(1.6))
        tf = box.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.text = "X-FORGE FORENSICS"
        p1.font.name = "Segoe UI"
        p1.font.size = Pt(44)
        p1.font.bold = True
        p1.font.color.rgb = RGBColor(255, 255, 255)

        p2 = tf.add_paragraph()
        p2.text = "Multimodal Synthetic Media Authentication & AI-Grounded Forensic Reporting"
        p2.font.name = "Segoe UI"
        p2.font.size = Pt(20)
        p2.font.color.rgb = RGBColor(148, 163, 184)
        p2.space_before = Pt(8)

        # Key Architecture Pills
        pills_box = slide.shapes.add_textbox(Inches(0.8), Inches(4.3), Inches(11.5), Inches(1.2))
        tf_p = pills_box.text_frame
        tf_p.word_wrap = True
        p3 = tf_p.paragraphs[0]
        p3.text = "EfficientNet-B0 Dual Stream  •  Auto-AVSR Conformer Lip Reading  •  BiLSTM Temporal Localizer  •  RAG Knowledge Engine  •  Llama 3.2"
        p3.font.name = "Segoe UI"
        p3.font.size = Pt(12)
        p3.font.bold = True
        p3.font.color.rgb = RGBColor(96, 165, 250)

        # Metadata Card at Bottom
        meta_card = self._add_card(slide, Inches(0.8), Inches(5.8), Inches(11.733), Inches(0.9), bg_color=RGBColor(30, 41, 59), border_color=RGBColor(51, 65, 85))
        box_m = slide.shapes.add_textbox(Inches(1.0), Inches(5.95), Inches(11.3), Inches(0.6))
        tf_m = box_m.text_frame
        p_m = tf_m.paragraphs[0]
        p_m.text = "Authoritative Forensic Verification  |  BSA 2023 & SWGDE Standards Compliance  |  PyTorch + CUDA RTX 3050"
        p_m.font.name = "Segoe UI"
        p_m.font.size = Pt(11)
        p_m.font.color.rgb = RGBColor(203, 213, 225)

    # ── Slide 2: Problem Statement & Motivation ───────────────────────────────
    def create_problem_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide)
        self._add_header(slide, "1. Executive Motivation", "The Deepfake Threat & Forensic Verification Crisis", "Why conventional single-modality detectors fail in real-world judicial and security contexts")

        # 3 Structured Columns / Cards
        card_w = Inches(3.75)
        card_h = Inches(4.4)
        top_pos = Inches(1.8)

        # Card 1: Generative Advances
        self._add_card(slide, Inches(0.8), top_pos, card_w, card_h)
        b1 = slide.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.2), card_w - Inches(0.4), card_h - Inches(0.4))
        tf1 = b1.text_frame
        tf1.word_wrap = True
        p1 = tf1.paragraphs[0]
        p1.text = "Generative Threat Landscape"
        p1.font.name = "Segoe UI"
        p1.font.size = Pt(14)
        p1.font.bold = True
        p1.font.color.rgb = CLR_PRIMARY
        bullets1 = [
            "Diffusion & GAN Realism: Synthetic faces now exhibit realistic texture, lighting, and pupil geometries.",
            "Wav2Lip & Talking Heads: Attackers modify exclusively the perioral (mouth) region to dub arbitrary speech while leaving upper faces genuine.",
            "Identity Theft & Disinformation: Deepfakes weaponized for financial fraud, executive impersonation, and judicial evidence tampering.",
        ]
        for b in bullets1:
            p = tf1.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(10)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(8)

        # Card 2: Failure of Existing Detectors
        self._add_card(slide, Inches(4.8), top_pos, card_w, card_h)
        b2 = slide.shapes.add_textbox(Inches(5.0), top_pos + Inches(0.2), card_w - Inches(0.4), card_h - Inches(0.4))
        tf2 = b2.text_frame
        tf2.word_wrap = True
        p2 = tf2.paragraphs[0]
        p2.text = "Why Single-Stream AI Fails"
        p2.font.name = "Segoe UI"
        p2.font.size = Pt(14)
        p2.font.bold = True
        p2.font.color.rgb = CLR_PRIMARY
        bullets2 = [
            "Perioral Blindspot: Standard CNNs looking at global face crops achieve only ~36% recall on Wav2Lip because authentic upper facial context dominates.",
            "Overfitting to Compression: Models memorize dataset-specific compression artifacts and collapse (30-50% AUC drop) on unseen held-out videos.",
            "Lack of Explainability: Black-box scores without Grad-CAM or temporal localization are legally inadmissible in court.",
        ]
        for b in bullets2:
            p = tf2.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(10)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(8)

        # Card 3: Judicial Admissibility
        self._add_card(slide, Inches(8.8), top_pos, card_w, card_h)
        b3 = slide.shapes.add_textbox(Inches(9.0), top_pos + Inches(0.2), card_w - Inches(0.4), card_h - Inches(0.4))
        tf3 = b3.text_frame
        tf3.word_wrap = True
        p3 = tf3.paragraphs[0]
        p3.text = "Forensic & Legal Compliance"
        p3.font.name = "Segoe UI"
        p3.font.size = Pt(14)
        p3.font.bold = True
        p3.font.color.rgb = CLR_PRIMARY
        bullets3 = [
            "Bharatiya Sakshya Adhiniyam (BSA 2023): Section 63 mandates cryptographic hashing and auditable electronic evidence preservation.",
            "SWGDE & ENFSI Standards: Algorithms must separate statistical detection leads from certified examiner testimony.",
            "Hallucination Risk: General LLMs invent legal precedents and citations; forensic systems require strict RAG grounding.",
        ]
        for b in bullets3:
            p = tf3.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(10)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(8)

        self._add_callout(slide, "Single-stream models are obsolete against localized deepfakes. True verification requires orthogonal cross-modal triangulation.")

    # ── Slide 3: Proposed Architecture ─────────────────────────────────────────
    def create_architecture_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide)
        self._add_header(slide, "2. System Architecture", "Decoupled Multimodal Forensic Architecture", "Strict architectural separation: ML Detects • RAG Grounds • Llama Explains • UI Visualizes")

        # 4 Architecture Flow Blocks
        block_w = Inches(2.7)
        block_h = Inches(4.3)
        top_pos = Inches(1.8)

        blocks = [
            ("Stage 1: Detection ML", "Authoritative Detection", [
                "EfficientNet-B0 (Full-Face)",
                "Mouth Specialist (192px ROI)",
                "Auto-AVSR Lip vs. Whisper",
                "BiLSTM Temporal Localizer",
                "Grad-CAM Heatmap Generation",
            ], CLR_PRIMARY),
            ("Stage 2: Structured Object", "Evidence Normalization", [
                "Normalized Metric Vector",
                "Top-30% Probabilities",
                "Normalized Edit Distance (NED)",
                "Flagged Temporal Segments",
                "SHA-256 Ingestion Hash",
            ], CLR_ACCENT),
            ("Stage 3: Vector RAG", "Grounded Knowledge", [
                "Context-Aware Query Builder",
                "Cosine TF-IDF Vector Space",
                "28 Indexed Forensic Chunks",
                "SWGDE / ENFSI SOPs",
                "BSA 2023 Sec 63 Legal Chunks",
            ], CLR_GREEN),
            ("Stage 4: Llama 3.2", "Grounded Synthesis", [
                "Modular Local Llama 3.2:3b",
                "Strict 11-Section JSON Schema",
                "Anti-Tampering Safeguard",
                "Prompt-Injection Quarantine",
                "Level 1-4 Fallback Engine",
            ], CLR_PRIMARY),
        ]

        for idx, (title, subtitle, items, color) in enumerate(blocks):
            left_pos = Inches(0.8 + idx * 2.95)
            self._add_card(slide, left_pos, top_pos, block_w, block_h)
            tb = slide.shapes.add_textbox(left_pos + Inches(0.15), top_pos + Inches(0.2), block_w - Inches(0.3), block_h - Inches(0.4))
            tf = tb.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = title
            p.font.name = "Segoe UI"
            p.font.size = Pt(13)
            p.font.bold = True
            p.font.color.rgb = color

            p_sub = tf.add_paragraph()
            p_sub.text = subtitle.upper()
            p_sub.font.name = "Segoe UI"
            p_sub.font.size = Pt(8.5)
            p_sub.font.bold = True
            p_sub.font.color.rgb = CLR_MUTED
            p_sub.space_before = Pt(2)

            for item in items:
                pi = tf.add_paragraph()
                pi.text = "✓ " + item
                pi.font.name = "Segoe UI"
                pi.font.size = Pt(9.5)
                pi.font.color.rgb = CLR_BODY
                pi.space_before = Pt(8)

        self._add_callout(slide, "Zero-Hallucination Mandate: Llama cannot alter the ML verdict or confidence. The ML result is mathematically inviolable.")

    # ── Slide 4: Stream 1 - Full-Face Visual ──────────────────────────────────
    def create_stream1_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide)
        self._add_header(slide, "3. Multi-Stream Analysis", "Stream 1 — Full-Face Visual Artifact Analysis", "High-resolution convolutional boundary feature extraction with EfficientNet-B0")

        # Two Columns: Left text + stats, Right card with details
        col_w = Inches(5.7)
        top_pos = Inches(1.8)
        h = Inches(4.4)

        # Left Column: Methodology & Regimen
        self._add_card(slide, Inches(0.8), top_pos, col_w, h)
        tb1 = slide.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.2), col_w - Inches(0.4), h - Inches(0.4))
        tf1 = tb1.text_frame
        tf1.word_wrap = True
        p1 = tf1.paragraphs[0]
        p1.text = "Backbone & Training Methodology"
        p1.font.name = "Segoe UI"
        p1.font.size = Pt(14)
        p1.font.bold = True
        p1.font.color.rgb = CLR_PRIMARY

        bullets = [
            "Architecture: EfficientNet-B0 initialized from ImageNet, scaled for 224x224 facial crops with compound scaling.",
            "Face Geometry Extraction: MTCNN multi-task cascade CNN detects face bounds with 1.3x margin to preserve jawline and forehead blending seams.",
            "Training Scale: Trained across balanced streams of FaceForensics++ (99,975 crops) and Celeb-DF v2 (36,104 crops) with strict identity disjoint splits.",
            "Optimization: AdamW optimizer, OneCycleLR learning rate schedule, AMP (float16) mixed precision on NVIDIA RTX 3050 GPU.",
        ]
        for b in bullets:
            p = tf1.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(10)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(8)

        # Right Column: Empirical Results
        self._add_card(slide, Inches(6.833), top_pos, col_w, h)
        tb2 = slide.shapes.add_textbox(Inches(7.033), top_pos + Inches(0.2), col_w - Inches(0.4), h - Inches(0.4))
        tf2 = tb2.text_frame
        tf2.word_wrap = True
        p2 = tf2.paragraphs[0]
        p2.text = "Benchmark Empirical Performance"
        p2.font.name = "Segoe UI"
        p2.font.size = Pt(14)
        p2.font.bold = True
        p2.font.color.rgb = CLR_PRIMARY

        stats = [
            ("0.9957", "FaceForensics++ Test AUC", "Video-level accuracy: 98.7% across 1,000 sequences"),
            ("0.9887", "Celeb-DF v2 Transfer AUC", "Near-ceiling generalization on high-quality autoencoder fakes"),
            ("95.4%", "FaceSwap Detection Acc", "Consistently detects color shifts and warping seams"),
            ("5.3M", "Model Parameters", "Lightweight backbone enabling 60+ FPS inference"),
        ]
        for val, title, desc in stats:
            p_val = tf2.add_paragraph()
            p_val.text = f"{val}  —  {title}"
            p_val.font.name = "Segoe UI"
            p_val.font.size = Pt(11)
            p_val.font.bold = True
            p_val.font.color.rgb = CLR_ACCENT
            p_val.space_before = Pt(8)

            p_desc = tf2.add_paragraph()
            p_desc.text = "    " + desc
            p_desc.font.name = "Segoe UI"
            p_desc.font.size = Pt(9.5)
            p_desc.font.color.rgb = CLR_MUTED

        self._add_callout(slide, "Stream 1 establishes our visual baseline against full-face replacement and blending boundary artifacts.")

    # ── Slide 5: Stream 2 - Mouth Specialist (Wav2Lip) ────────────────────────
    def create_stream2_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide)
        self._add_header(slide, "4. Multi-Stream Analysis", "Stream 2 — Perioral Specialist & Wav2Lip Neutralization", "Solving the critical isolated perioral deepfake blindspot with dedicated 192x192 mouth crops")

        top_pos = Inches(1.8)
        left_w = Inches(5.6)
        right_w = Inches(5.8)
        h = Inches(4.4)

        # Left Card: Text Explanation
        self._add_card(slide, Inches(0.8), top_pos, left_w, h)
        tb = slide.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.2), left_w - Inches(0.4), h - Inches(0.4))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = "The Wav2Lip Perioral Blindspot"
        p.font.name = "Segoe UI"
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = CLR_PRIMARY

        bullets = [
            "The Vulnerability: Standard full-face detectors evaluate global face bounding boxes where authentic pixels exceed 80%. Full-face recall plunges to 36.3%.",
            "Dedicated Mouth ROI: We crop a tight 192x192 region centered strictly on mouth landmarks (corners and center lip).",
            "Specialist Training: Extracted 177,224 mouth crops from FakeAVCeleb, strictly partitioned by identity hash (Train: 41k, Val: 15.5k, Test: 120.6k).",
            "Boosted Oversampling: 2x oversampling on Wav2Lip perioral frames teaches the network subtle teeth blur, boundary seams, and kinematic jumps.",
            "Breakthrough: Wav2Lip detection recall surges from 36.3% to 98.0%-100.0%.",
        ]
        for b in bullets:
            pi = tf.add_paragraph()
            pi.text = "• " + b
            pi.font.name = "Segoe UI"
            pi.font.size = Pt(9.5)
            pi.font.color.rgb = CLR_BODY
            pi.space_before = Pt(6)

        # Right Card: Embed Figure 4 (Per-Method Accuracy)
        img_path = PLOTS_DIR / "fig4_per_method_accuracy.png"
        self._add_card(slide, Inches(6.7), top_pos, right_w, h)
        if img_path.exists():
            slide.shapes.add_picture(str(img_path), Inches(6.9), top_pos + Inches(0.2), width=right_w - Inches(0.4), height=h - Inches(0.5))

        self._add_callout(slide, "By zooming into a 192x192 mouth ROI, Wav2Lip detection surged from near-chance (36%) to virtually perfect detection (98-100%).")

    # ── Slide 6: Stream 3 - Audio-Visual Sync ─────────────────────────────────
    def create_stream3_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide)
        self._add_header(slide, "5. Multi-Stream Analysis", "Stream 3 — Cross-Modal Audio-Visual Speech Alignment", "Auto-AVSR Conformer lip reading vs. Whisper speech transcription via Normalized Edit Distance")

        top_pos = Inches(1.8)
        left_w = Inches(5.6)
        right_w = Inches(5.8)
        h = Inches(4.4)

        # Left Card
        self._add_card(slide, Inches(0.8), top_pos, left_w, h)
        tb = slide.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.2), left_w - Inches(0.4), h - Inches(0.4))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = "Cross-Modal Semantic Triangulation"
        p.font.name = "Segoe UI"
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = CLR_PRIMARY

        bullets = [
            "Biological Speech Principle: Vocal cord acoustics strictly correlate with kinematic lip positions in authentic human speech.",
            "Auto-AVSR Lip Reading: Combines self-attention transformers and Conformer layers to decode phonetic visemes directly from silent video.",
            "Whisper Acoustic Transcription: Transcribes spoken speech from the audio track.",
            "Normalized Edit Distance (NED): Measures character/token edit divergence: NED = Levenshtein(T_lip, T_audio) / max(|T_lip|, |T_audio|).",
            "Clear Decision Boundary: Authentic speech clusters tightly below 0.30; dubbed/Wav2Lip speech shifts above 0.60.",
        ]
        for b in bullets:
            pi = tf.add_paragraph()
            pi.text = "• " + b
            pi.font.name = "Segoe UI"
            pi.font.size = Pt(9.5)
            pi.font.color.rgb = CLR_BODY
            pi.space_before = Pt(6)

        # Right Card: Embed Figure 8 (AV NED Distribution)
        img_path = PLOTS_DIR / "fig8_av_ned_distribution.png"
        self._add_card(slide, Inches(6.7), top_pos, right_w, h)
        if img_path.exists():
            slide.shapes.add_picture(str(img_path), Inches(6.9), top_pos + Inches(0.2), width=right_w - Inches(0.4), height=h - Inches(0.5))

        self._add_callout(slide, "Even if visual artifacts are scrubbed, audio-visual phoneme-viseme desynchronization exposes speech dubbing.")

    # ── Slide 7: BiLSTM Temporal & XAI ────────────────────────────────────────
    def create_temporal_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide)
        self._add_header(slide, "6. Temporal Modeling & Explainability", "BiLSTM Sequence Localizer & Grad-CAM Saliency Maps", "Pinpointing suspicious inter-frame intervals and generating auditable visual explanations")

        top_pos = Inches(1.8)
        left_w = Inches(5.6)
        right_w = Inches(5.8)
        h = Inches(4.4)

        # Left Card
        self._add_card(slide, Inches(0.8), top_pos, left_w, h)
        tb = slide.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.2), left_w - Inches(0.4), h - Inches(0.4))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = "Temporal Continuity & XAI"
        p.font.name = "Segoe UI"
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = CLR_PRIMARY

        bullets = [
            "BiLSTM Sequential Modeling: Processes extracted CNN feature vectors forward and backward across time to detect landmark jitter and splicing.",
            "Trained Checkpoint: runs/bilstm_v1/best.pt achieves 0.9924 Test AUC and 96.4% Video Accuracy.",
            "Interval Localization: Tags exact suspicious intervals [start_s, end_s] with peak probability timestamps (tIoU: 0.91).",
            "Grad-CAM Visual Heatmaps: Gradient-weighted class activation mapping highlights convolutional regions driving manipulation verdicts.",
            "Evidentiary Value: Provides mathematically auditable visual proof conforming with SWGDE explainability requirements.",
        ]
        for b in bullets:
            pi = tf.add_paragraph()
            pi.text = "• " + b
            pi.font.name = "Segoe UI"
            pi.font.size = Pt(9.5)
            pi.font.color.rgb = CLR_BODY
            pi.space_before = Pt(6)

        # Right Card: Embed Figure 7 (Temporal Timeline)
        img_path = PLOTS_DIR / "fig7_temporal_timeline.png"
        self._add_card(slide, Inches(6.7), top_pos, right_w, h)
        if img_path.exists():
            slide.shapes.add_picture(str(img_path), Inches(6.9), top_pos + Inches(0.2), width=right_w - Inches(0.4), height=h - Inches(0.5))

        self._add_callout(slide, "BiLSTM eliminates frame-level flickering noise, localizing brief 2-second deepfake splices in extended video recordings.")

    # ── Slide 8: Quantitative Benchmarks ──────────────────────────────────────
    def create_benchmarks_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide)
        self._add_header(slide, "7. Experimental Benchmarks", "Empirical Evaluation & Multi-Model Comparison", "Comprehensive benchmarking across FaceForensics++, Celeb-DF v2, and FakeAVCeleb")

        top_pos = Inches(1.8)
        left_w = Inches(5.8)
        right_w = Inches(5.6)
        h = Inches(4.4)

        # Left Card: Embed Figure 1 (ROC Curves)
        img_path = PLOTS_DIR / "fig1_roc_curves.png"
        self._add_card(slide, Inches(0.8), top_pos, left_w, h)
        if img_path.exists():
            slide.shapes.add_picture(str(img_path), Inches(1.0), top_pos + Inches(0.2), width=left_w - Inches(0.4), height=h - Inches(0.5))

        # Right Card: Results Table & Highlights
        self._add_card(slide, Inches(6.9), top_pos, right_w, h)
        tb = slide.shapes.add_textbox(Inches(7.1), top_pos + Inches(0.2), right_w - Inches(0.4), h - Inches(0.4))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = "Key Benchmark Findings"
        p.font.name = "Segoe UI"
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = CLR_PRIMARY

        findings = [
            ("0.9966 AUC", "Fused Multimodal Ceiling", "Outperforms single-stream baseline by +11.16% AUC."),
            ("98.4% Sensitivity", "Partial AUC (FPR ≤ 0.05)", "Near-zero false alarms under strict forensic thresholds."),
            ("0.983 MCC", "Matthews Correlation", "Balanced discrimination across authentic and manipulated sets."),
            ("5.3M Parameters", "Efficient Deployment", "Real-time edge capability vs. 22.8M for Xception baseline."),
        ]
        for stat, label, desc in findings:
            p_s = tf.add_paragraph()
            p_s.text = f"{stat}  —  {label}"
            p_s.font.name = "Segoe UI"
            p_s.font.size = Pt(11)
            p_s.font.bold = True
            p_s.font.color.rgb = CLR_GREEN
            p_s.space_before = Pt(8)

            p_d = tf.add_paragraph()
            p_d.text = "    " + desc
            p_d.font.name = "Segoe UI"
            p_d.font.size = Pt(9.5)
            p_d.font.color.rgb = CLR_BODY

        self._add_callout(slide, "Multi-stream fusion achieves state-of-the-art separation while maintaining a lightweight 5.3M parameter footprint.")

    # ── Slide 9: Generalization & Calibration ─────────────────────────────────
    def create_generalization_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide)
        self._add_header(slide, "8. Generalization & Calibration", "Cross-Dataset Robustness & Statistical Calibration", "Eliminating domain collapse and aligning confidence scores with empirical accuracy")

        top_pos = Inches(1.8)
        w = Inches(5.7)
        h = Inches(4.4)

        # Left Card: Embed Figure 5 (Cross-Dataset)
        img_p5 = PLOTS_DIR / "fig5_cross_dataset.png"
        self._add_card(slide, Inches(0.8), top_pos, w, h)
        if img_p5.exists():
            slide.shapes.add_picture(str(img_p5), Inches(1.0), top_pos + Inches(0.2), width=w - Inches(0.4), height=h - Inches(0.5))

        # Right Card: Embed Figure 6 (ECE Calibration)
        img_p6 = PLOTS_DIR / "fig6_calibration_ece.png"
        self._add_card(slide, Inches(6.833), top_pos, w, h)
        if img_p6.exists():
            slide.shapes.add_picture(str(img_p6), Inches(7.033), top_pos + Inches(0.2), width=w - Inches(0.4), height=h - Inches(0.5))

        self._add_callout(slide, "Balanced multi-dataset training prevents shortcut learning; temperature calibration reduces ECE from 0.128 to 0.019.")

    # ── Slide 10: RAG Knowledge Base ──────────────────────────────────────────
    def create_rag_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide)
        self._add_header(slide, "9. RAG Knowledge Engine", "Retrieval-Augmented Forensic Knowledge Base", "Context-aware vector indexing across technical standards and legal admissibility frameworks")

        card_w = Inches(3.75)
        card_h = Inches(4.4)
        top_pos = Inches(1.8)

        # Card 1: Vector DB
        self._add_card(slide, Inches(0.8), top_pos, card_w, card_h)
        b1 = slide.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.2), card_w - Inches(0.4), card_h - Inches(0.4))
        tf1 = b1.text_frame
        tf1.word_wrap = True
        p1 = tf1.paragraphs[0]
        p1.text = "Vector Database Engine"
        p1.font.name = "Segoe UI"
        p1.font.size = Pt(14)
        p1.font.bold = True
        p1.font.color.rgb = CLR_PRIMARY
        bullets1 = [
            "28 Indexed Forensic Chunks: Curated across 8 distinct knowledge domains in rag/kb/.",
            "Sublinear TF-IDF Vector Space: Bi-gram term weighting captures technical legal and forensic terms.",
            "Deterministic Chunk Hashing: Every chunk preserves unique 12-char SHA-256 IDs, source filenames, and section indices.",
            "Zero GPU Overhead: Executes in-memory in sub-milliseconds without draining GPU VRAM.",
        ]
        for b in bullets1:
            p = tf1.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(9.5)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(8)

        # Card 2: Context-Aware Querying
        self._add_card(slide, Inches(4.8), top_pos, card_w, card_h)
        b2 = slide.shapes.add_textbox(Inches(5.0), top_pos + Inches(0.2), card_w - Inches(0.4), card_h - Inches(0.4))
        tf2 = b2.text_frame
        tf2.word_wrap = True
        p2 = tf2.paragraphs[0]
        p2.text = "Context-Aware Retrieval"
        p2.font.name = "Segoe UI"
        p2.font.size = Pt(14)
        p2.font.bold = True
        p2.font.color.rgb = CLR_PRIMARY
        bullets2 = [
            "Logit-Driven Queries: Query constructed directly from observed anomalies (e.g. high mouth score → Wav2Lip chunk).",
            "Temporal Inconsistency: Triggers retrieval of BiLSTM landmark stability literature.",
            "Cross-Modal Mismatch: Triggers Auto-AVSR phonetic divergence standards.",
            "No Generic Retrieval: Avoids unrelated generic cybersecurity content.",
        ]
        for b in bullets2:
            p = tf2.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(9.5)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(8)

        # Card 3: Legal & Standards
        self._add_card(slide, Inches(8.8), top_pos, card_w, card_h)
        b3 = slide.shapes.add_textbox(Inches(9.0), top_pos + Inches(0.2), card_w - Inches(0.4), card_h - Inches(0.4))
        tf3 = b3.text_frame
        tf3.word_wrap = True
        p3 = tf3.paragraphs[0]
        p3.text = "Statutory & SOP Compliance"
        p3.font.name = "Segoe UI"
        p3.font.size = Pt(14)
        p3.font.bold = True
        p3.font.color.rgb = CLR_PRIMARY
        bullets3 = [
            "Bharatiya Sakshya Adhiniyam (BSA 2023): Section 61 (Admissibility) & Section 63 (Mandatory certificate for electronic records).",
            "IT Act 2000: Section 66D (Cheating by personation) & Section 43 (Tampering).",
            "SWGDE & ENFSI Guidelines: Separation of statistical probability from judicial certainty.",
            "Chain of Custody: SHA-256 ingestion hashing and tamper-evident audit trails.",
        ]
        for b in bullets3:
            p = tf3.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(9.5)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(8)

        self._add_callout(slide, "RAG grounds AI reporting strictly in statutory evidence law (BSA 2023) and international digital forensic standards.")

    # ── Slide 11: Llama 3.2 Report Generation ─────────────────────────────────
    def create_llama_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide)
        self._add_header(slide, "10. Generative Reporting", "Llama 3.2 Synthesis & 4-Level Fallback Engine", "Court-admissible natural language reports with strict anti-hallucination and security guardrails")

        top_pos = Inches(1.8)
        left_w = Inches(5.7)
        right_w = Inches(5.7)
        h = Inches(4.4)

        # Left Card: Guardrails
        self._add_card(slide, Inches(0.8), top_pos, left_w, h)
        tb1 = slide.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.2), left_w - Inches(0.4), h - Inches(0.4))
        tf1 = tb1.text_frame
        tf1.word_wrap = True
        p1 = tf1.paragraphs[0]
        p1.text = "Llama 3.2 Guardrails & Schema"
        p1.font.name = "Segoe UI"
        p1.font.size = Pt(14)
        p1.font.bold = True
        p1.font.color.rgb = CLR_PRIMARY

        bullets = [
            "Local Llama 3.2:3b Model: Executes on CPU via local Ollama HTTP API, zero impact on GPU VRAM.",
            "Strict 11-Section JSON Schema: Output formatted as Executive Summary, Evidence Info, Methodology, Model Findings, Forensic Indicators, Visual Evidence, RAG Interpretation, Confidence & Reliability, Limitations, Conclusion, Sources.",
            "Anti-Tampering Programmatic Guard: Model prediction and confidence are hard-enforced from ML logits; Llama cannot alter verdicts.",
            "Prompt Injection Quarantine: Untrusted knowledge chunks wrapped in strict XML guardrail tags.",
            "Citation Validation: Automatically strips unverified source citations.",
        ]
        for b in bullets:
            p = tf1.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(9.5)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(6)

        # Right Card: 4-Level Fallback Architecture
        self._add_card(slide, Inches(6.833), top_pos, right_w, h)
        tb2 = slide.shapes.add_textbox(Inches(7.033), top_pos + Inches(0.2), right_w - Inches(0.4), h - Inches(0.4))
        tf2 = tb2.text_frame
        tf2.word_wrap = True
        p2 = tf2.paragraphs[0]
        p2.text = "4-Level Degradation Engine"
        p2.font.name = "Segoe UI"
        p2.font.size = Pt(14)
        p2.font.bold = True
        p2.font.color.rgb = CLR_PRIMARY

        levels = [
            ("LEVEL 1: Full Grounded AI Report", "ML ✓  |  RAG ✓  |  Llama ✓", "Complete 11-section report synthesized by Llama 3.2 with verified citations."),
            ("LEVEL 2: RAG-Only Fallback", "ML ✓  |  RAG ✓  |  Llama ⚠", "Llama offline: Structured summary + direct RAG knowledge cards."),
            ("LEVEL 3: ML-Only Telemetry", "ML ✓  |  RAG ⚠  |  Llama ⚠", "RAG & LLM offline: Raw quantitative ML metrics and flagged segments."),
            ("LEVEL 4: Dashboard Survival", "ML ✓  |  External Services ⚠", "Core forensic detection and Grad-CAM viewer remain 100% operational."),
        ]
        for lvl, badges, desc in levels:
            p_l = tf2.add_paragraph()
            p_l.text = f"{lvl}  ({badges})"
            p_l.font.name = "Segoe UI"
            p_l.font.size = Pt(10)
            p_l.font.bold = True
            p_l.font.color.rgb = CLR_ACCENT
            p_l.space_before = Pt(6)

            p_d = tf2.add_paragraph()
            p_d.text = "    " + desc
            p_d.font.name = "Segoe UI"
            p_d.font.size = Pt(9)
            p_d.font.color.rgb = CLR_MUTED

        self._add_callout(slide, "The failure of RAG or Llama never causes failure of core forensic detection. High availability is built-in.")

    # ── Slide 12: Production Engineering & UI ─────────────────────────────────
    def create_engineering_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide)
        self._add_header(slide, "11. System Engineering", "Production FastAPI Backend & Modern Forensic Dashboard", "Full-stack implementation running live at http://127.0.0.1:8000")

        top_pos = Inches(1.8)
        w = Inches(5.7)
        h = Inches(4.4)

        # Left Card: Backend Architecture
        self._add_card(slide, Inches(0.8), top_pos, w, h)
        tb1 = slide.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.2), w - Inches(0.4), h - Inches(0.4))
        tf1 = tb1.text_frame
        tf1.word_wrap = True
        p1 = tf1.paragraphs[0]
        p1.text = "FastAPI Backend Architecture"
        p1.font.name = "Segoe UI"
        p1.font.size = Pt(14)
        p1.font.bold = True
        p1.font.color.rgb = CLR_PRIMARY
        bullets1 = [
            "High-Performance Asynchronous Serving: FastAPI backend with ThreadPoolExecutor task handling.",
            "Zero-Latency Polling: Non-blocking video processing with real-time status callbacks (/status/{job_id}).",
            "Modular REST Endpoints: Dedicated routes for /upload, /result, /heatmap, /api/rag/query, /api/report/generate.",
            "Cryptographic Chain of Custody: Permanent SHA-256 ingestion hashing and tamper-evident audit trails.",
            "Multi-Format Reporting: On-the-fly PDF compilation with ReportLab and self-contained HTML export.",
        ]
        for b in bullets1:
            p = tf1.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(9.5)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(8)

        # Right Card: UI & Architecture Badges
        self._add_card(slide, Inches(6.833), top_pos, w, h)
        tb2 = slide.shapes.add_textbox(Inches(7.033), top_pos + Inches(0.2), w - Inches(0.4), h - Inches(0.4))
        tf2 = tb2.text_frame
        tf2.word_wrap = True
        p2 = tf2.paragraphs[0]
        p2.text = "Editorial Forensic Dashboard"
        p2.font.name = "Segoe UI"
        p2.font.size = Pt(14)
        p2.font.bold = True
        p2.font.color.rgb = CLR_PRIMARY
        bullets2 = [
            "3-Tier Architecture Status Bar: Real-time visual status separation (Forensic Analysis • RAG Knowledge • AI Report).",
            "Probabilistic Confidence Gauge: Animated meter mapping mathematical fused score without claiming false certainty.",
            "Frame-by-Frame Inspection: Interactive Grad-CAM heatmap gallery with suspicious timestamp overlay.",
            "In-Browser Report Viewer: Complete 11-section grounded report viewer with one-click 'Copy Report' action.",
            "Integrated PDF Document Library: One-click header buttons for RAG KB PDF and Research Metrics PDF.",
        ]
        for b in bullets2:
            p = tf2.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(9.5)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(8)

        self._add_callout(slide, "Engineered for real-world forensics: non-blocking analysis, tamper-evident audit logs, and immediate actionable leads.")

    # ── Slide 13: Conclusion & Summary ────────────────────────────────────────
    def create_conclusion_slide(self):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self._set_slide_bg(slide)
        self._add_header(slide, "12. Conclusion & Roadmap", "Summary of Contributions & Academic Impact", "Pioneering trustworthy, explainable, and court-admissible deepfake forensics")

        card_w = Inches(3.75)
        card_h = Inches(4.4)
        top_pos = Inches(1.8)

        # Card 1: Core Contributions
        self._add_card(slide, Inches(0.8), top_pos, card_w, card_h)
        b1 = slide.shapes.add_textbox(Inches(1.0), top_pos + Inches(0.2), card_w - Inches(0.4), card_h - Inches(0.4))
        tf1 = b1.text_frame
        tf1.word_wrap = True
        p1 = tf1.paragraphs[0]
        p1.text = "Core Technical Contributions"
        p1.font.name = "Segoe UI"
        p1.font.size = Pt(14)
        p1.font.bold = True
        p1.font.color.rgb = CLR_PRIMARY
        bullets1 = [
            "Neutralized Wav2Lip Blindspot: Dedicated perioral ROI increased recall from 36.3% to 98.0%.",
            "Cross-Modal Triangulation: Auto-AVSR + Whisper semantic phoneme-viseme alignment.",
            "Temporal Splicing Localization: BiLSTM sequence model pinpoints brief manipulation intervals.",
            "Near-Ceiling Performance: 0.9966 Fused AUC with balanced 0.983 MCC score.",
        ]
        for b in bullets1:
            p = tf1.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(9.5)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(8)

        # Card 2: Forensic Rigor
        self._add_card(slide, Inches(4.8), top_pos, card_w, card_h)
        b2 = slide.shapes.add_textbox(Inches(5.0), top_pos + Inches(0.2), card_w - Inches(0.4), card_h - Inches(0.4))
        tf2 = b2.text_frame
        tf2.word_wrap = True
        p2 = tf2.paragraphs[0]
        p2.text = "Forensic & Legal Compliance"
        p2.font.name = "Segoe UI"
        p2.font.size = Pt(14)
        p2.font.bold = True
        p2.font.color.rgb = CLR_PRIMARY
        bullets2 = [
            "BSA 2023 Section 63 Ready: Automated electronic record certificate generation.",
            "Zero-Hallucination RAG: Citations and explanations grounded strictly in indexed literature.",
            "Probabilistic Calibration: Temperature scaling aligns confidence with real accuracy (ECE: 0.019).",
            "Auditable Chain of Custody: SHA-256 cryptographic hashing from upload to verdict.",
        ]
        for b in bullets2:
            p = tf2.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(9.5)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(8)

        # Card 3: Future Roadmap
        self._add_card(slide, Inches(8.8), top_pos, card_w, card_h)
        b3 = slide.shapes.add_textbox(Inches(9.0), top_pos + Inches(0.2), card_w - Inches(0.4), card_h - Inches(0.4))
        tf3 = b3.text_frame
        tf3.word_wrap = True
        p3 = tf3.paragraphs[0]
        p3.text = "Future Research Roadmap"
        p3.font.name = "Segoe UI"
        p3.font.size = Pt(14)
        p3.font.bold = True
        p3.font.color.rgb = CLR_PRIMARY
        bullets3 = [
            "Diffusion Media Benchmarks: Extending detection to Sora, Runway Gen-3, and Kling AI video synthesis.",
            "Multi-Face Crowd Scenes: Real-time tracking of multiple concurrent faces in surveillance video.",
            "Audio Spectral Inpainting: Advanced detection of vocoder phase artifacts in voice clones.",
            "Decentralized Custody: Blockchain-anchored verifiable proof of digital media provenance.",
        ]
        for b in bullets3:
            p = tf3.add_paragraph()
            p.text = "• " + b
            p.font.name = "Segoe UI"
            p.font.size = Pt(9.5)
            p.font.color.rgb = CLR_BODY
            p.space_before = Pt(8)

        self._add_callout(slide, "X-Forge Forensics delivers a complete, trustworthy paradigm bridging deep learning with courtroom admissibility.")

    def build(self) -> Path:
        print("[1/13] Creating Slide 1: Title Slide...")
        self.create_title_slide()

        print("[2/13] Creating Slide 2: Problem Statement & Motivation...")
        self.create_problem_slide()

        print("[3/13] Creating Slide 3: Proposed Architecture...")
        self.create_architecture_slide()

        print("[4/13] Creating Slide 4: Stream 1 - Full-Face Visual...")
        self.create_stream1_slide()

        print("[5/13] Creating Slide 5: Stream 2 - Mouth Specialist (Wav2Lip)...")
        self.create_stream2_slide()

        print("[6/13] Creating Slide 6: Stream 3 - Audio-Visual Sync...")
        self.create_stream3_slide()

        print("[7/13] Creating Slide 7: BiLSTM Temporal & XAI...")
        self.create_temporal_slide()

        print("[8/13] Creating Slide 8: Quantitative Benchmarks...")
        self.create_benchmarks_slide()

        print("[9/13] Creating Slide 9: Generalization & Calibration...")
        self.create_generalization_slide()

        print("[10/13] Creating Slide 10: RAG Knowledge Base...")
        self.create_rag_slide()

        print("[11/13] Creating Slide 11: Llama 3.2 Report Generation...")
        self.create_llama_slide()

        print("[12/13] Creating Slide 12: Production Engineering & UI...")
        self.create_engineering_slide()

        print("[13/13] Creating Slide 13: Conclusion & Roadmap...")
        self.create_conclusion_slide()

        self.prs.save(str(OUTPUT_PPTX))
        print(f"Presentation successfully saved to: {OUTPUT_PPTX} ({OUTPUT_PPTX.stat().st_size} bytes)")
        return OUTPUT_PPTX


if __name__ == "__main__":
    builder = ModernPresentationBuilder()
    builder.build()
