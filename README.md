<div align="center">

# X-Forge Forensics

### Multimodal Synthetic Media Authentication & Legal-Grounded Reporting

*A multi-stream deepfake video detection platform combining full-face spatial analysis, perioral lip-sync forensics, audio-visual phonetic alignment, BiLSTM temporal localization, Grad-CAM explainability, and RAG-grounded legal reporting.*

<br />

![Python](https://img.shields.io/badge/Python-3.10%20|%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0%20%2B%20BiLSTM-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-v6.0.0-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Whisper](https://img.shields.io/badge/OpenAI%20Whisper-Small-412991?style=for-the-badge&logo=openai&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Llama%203.2%203B-000000?style=for-the-badge&logo=ollama&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Job%20Store-003B57?style=for-the-badge&logo=sqlite&logoColor=white)

<br />

[Architecture](#-architecture) ·
[Benchmarks](#-measured-benchmarks) ·
[Quick Start](#-quick-start) ·
[API Reference](#-api-reference) ·
[RAG & Reporting](#-rag-knowledge-base--reporting) ·
[Project Structure](#-project-structure)

</div>

---

## Why X-Forge Forensics?

Single-stream face detectors often achieve high scores on face-swap datasets (e.g., FaceForensics++), yet miss subtle **speech-driven lip-sync manipulations** such as Wav2Lip and lack courtroom-ready auditability.

**X-Forge Forensics** addresses both gaps:

- **Targeted Multi-Stream Detection** — Pairs a full-face EfficientNet-B0 (`224×224`) with a dedicated perioral/mouth specialist (`192×192`), cross-modal lip-reading vs. audio transcription alignment, and a BiLSTM temporal localizer.
- **Explainable & Auditable** — Generates per-frame **Grad-CAM** visual heatmaps, timestamps suspicious intervals, and computes **SHA-256 chain-of-custody hashes** for both uploaded evidence and model checkpoints.
- **Standards-Grounded Reports** — Synthesizes structured forensic reports (JSON, HTML, PDF) grounded in an 8-document forensic corpus covering **SWGDE**, **ISO/IEC 27037**, and **Bharatiya Sakshya Adhiniyam (BSA) 2023 Section 63**, with a 4-level graceful fallback if Ollama or RAG is offline.
- **Production-Ready Local Stack** — FastAPI backend, single-page forensic dashboard, SQLite persistent job store, and automatic fallback from Celery/Redis to a local thread executor on Windows.

---

## Architecture

```mermaid
flowchart LR
    U["Uploaded Video (.mp4/.avi/.mov/.mkv/.webm)"] --> H["SHA-256 Hashing & Job Queue"]
    H --> M["MTCNN Face & Mouth Extraction"]

    M --> S1["Stream 1: Full-Face EfficientNet-B0 (224x224)"]
    M --> S2["Stream 2: Mouth Specialist EfficientNet-B0 (192x192)"]
    U --> S3["Stream 3: Auto-AVSR vs. Whisper (NED / WER / CER)"]
    S1 --> S4["Stream 4: BiLSTM Temporal Localizer"]
    S2 --> S4

    S1 --> F["Weighted Multimodal Fusion (0.55 / 0.25 / 0.20)"]
    S2 --> F
    S3 --> F
    S4 --> X["Grad-CAM Heatmaps & Flagged Segments"]

    F --> R["RAG Vector Retriever (8 Forensic Standards)"]
    X --> R
    R --> L["Llama 3.2:3B via Ollama (4-Level Fallback)"]
    L --> O["Dashboard · JSON · HTML · PDF Report"]
```

### Core Streams

| Stream | Component | Input | Purpose |
| :--- | :--- | :--- | :--- |
| **1. Full-Face Spatial** | EfficientNet-B0 (`runs/multi_v1/best.pt`) | `224×224` MTCNN face crop | Detects face swaps, blending boundaries, and synthetic textures |
| **2. Perioral Specialist** | EfficientNet-B0 (`runs/mouth_v1/best.pt`) | `192×192` mouth ROI | Targets Wav2Lip and speech-driven lip-sync artifacts |
| **3. Audio-Visual Sync** | Auto-AVSR Conformer + OpenAI Whisper (`small`) | Video mouth track + audio | Measures cross-modal phonetic mismatch (`NED`, `WER`, `CER`) |
| **4. Temporal & XAI** | 2-layer BiLSTM (`runs/bilstm_v1/best.pt`) + Grad-CAM | 1280-d sequence embeddings | Localizes tampered intervals over time and highlights manipulated regions |

> **Default Fusion Weights:** `(fullface: 0.55, mouth: 0.25, av: 0.20)` sampled every `0.25 s`, configurable in [`api/config.py`](api/config.py).  
> **Graceful Degradation:** Runs cleanly on **CPU or CUDA**, falls back from **Celery/Redis** to `ThreadPoolExecutor` when Redis is unavailable, and skips the Auto-AVSR branch cleanly if the external checkpoint or `mediapipe` is absent.

---

## Measured Benchmarks

All values below are taken directly from the saved evaluation logs in `runs/*/results.json`.

### 1. Multi-Dataset Full-Face Stream (`runs/multi_v1`)

| Test Split | Frame Acc | Frame AUC | Video Acc | Video AUC |
| :--- | :---: | :---: | :---: | :---: |
| **FaceForensics++** | 92.27% | **0.9738** | **98.72%** | **0.9957** |
| **Celeb-DF v2** | 90.46% | **0.9801** | 94.31% | **0.9887** |
| **FakeAVCeleb** | 69.66% | 0.8732 | 55.81% | 0.8823 |

<details>
<summary><b>View per-method accuracy breakdown (<code>multi_v1</code>)</b></summary>

| Dataset / Manipulation | Frame Accuracy |
| :--- | :---: |
| `ffpp/FaceSwap` | 96.92% |
| `ffpp/FaceShifter` | 96.47% |
| `ffpp/Deepfakes` | 94.74% |
| `ffpp/original` | 94.40% |
| `ffpp/Face2Face` | 93.14% |
| `ffpp/NeuralTextures` | 69.49% |
| `celebdf/Celeb-synthesis` | 96.32% |
| `celebdf/YouTube-real` | 89.79% |
| `celebdf/Celeb-real` | 87.95% |
| `favc/rtvc` | 97.30% |
| `favc/real` | 97.10% |
| `favc/faceswap` | 92.32% |
| `favc/faceswap-wav2lip` | 81.91% |
| `favc/fsgan-wav2lip` | 53.53% |
| `favc/fsgan` | 49.65% |
| `favc/wav2lip` | **19.14%** *(addressed by Mouth Specialist below)* |

</details>

### 2. Perioral / Mouth Specialist (`runs/mouth_v1` — FakeAVCeleb Mouth)

Because full-face models struggle with subtle lip-sync edits (`favc/wav2lip`: **19.14%**), X-Forge pairs `multi_v1` with a dedicated `192×192` mouth-ROI specialist:

| Metric | Score |
| :--- | :---: |
| **Frame Accuracy** | **99.52%** |
| **Frame AUC** | **0.9996** |
| **Video Accuracy** | **99.76%** |
| **Video AUC** | **0.99996** |

<details>
<summary><b>View per-category accuracy breakdown (<code>mouth_v1</code>)</b></summary>

| Category | Accuracy |
| :--- | :---: |
| `FakeVideo-FakeAudio` | 99.88% |
| `FakeVideo-RealAudio` | 99.03% |
| `RealVideo-FakeAudio` | 98.65% |
| `RealVideo-RealAudio` | 98.53% |

</details>

### 3. Temporal Localizer & Baseline

| Model | Split / Metric | Score | Key Config |
| :--- | :--- | :---: | :--- |
| **BiLSTM Temporal Localizer** (`runs/bilstm_v1`) | Test AUC / Best Val AUC | **0.9924** / 0.9922 | `seq_len=32`, `hidden=256`, `layers=2`, `dropout=0.3` |
| **FF++ Baseline EfficientNet-B0** (`runs/effb0_v1`) | Test Video Acc / Video AUC | **98.72%** / **0.9966** | Frame Acc 92.11%, Frame AUC 0.9739 |

---

## Quick Start

### Prerequisites

- **Python** 3.10 or 3.11 (recommended)
- **FFmpeg** (required for audio extraction / Whisper)
- *(Optional)* **NVIDIA GPU** with CUDA 12.1+
- *(Optional)* **[Ollama](https://ollama.com/)** with `llama3.2:3b` for AI-synthesized narrative reports
- *(Optional)* **Auto-AVSR checkpoint** (`vsr_trlrs2lrs3vox2avsp_base.pth`, ~955 MB) placed in `auto_avsr/pretrained_models/` to enable visual lip-reading (Stream 3)

### 1. Clone & Set Up Environment

```powershell
git clone https://github.com/Anisha1-AI/X_Forge_Forensics.git
cd X_Forge_Forensics

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install PyTorch (CUDA 12.1 example — swap /cu121 for /cpu if no GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install project dependencies
pip install -r requirements.txt
pip install aiofiles
```

### 2. *(Optional)* Start Ollama for Grounded LLM Reports

```powershell
ollama pull llama3.2:3b
ollama run llama3.2:3b
```

### 3. Launch the Server

```powershell
python start_api.py
```

*(On Windows, you can also double-click `run.bat`.)*

| Service | URL |
| :--- | :--- |
| **Web UI Dashboard** | http://127.0.0.1:8000/ |
| **Interactive Swagger Docs** | http://127.0.0.1:8000/docs |
| **ReDoc** | http://127.0.0.1:8000/redoc |
| **Health & Model Status** | http://127.0.0.1:8000/health |

### 4. Run a Quick Smoke Test

Test via the dashboard drag-and-drop uploader, or from PowerShell:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/upload" -F "file=@samples/sample_wav2lip_fake.mp4"
```

---

## API Reference

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | Active models, SHA-256 checkpoint hashes, device/GPU info, API version |
| `POST` | `/upload` | Upload video (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, max `500 MB`); returns `job_id` & SHA-256 |
| `GET` | `/status/{job_id}` | Poll job lifecycle (`queued`, `running`, `done`, `failed`) |
| `GET` | `/result/{job_id}` | Full `ForensicResult` JSON with stream scores, timestamps, and metadata |
| `GET` | `/heatmaps/{job_id}` | List generated Grad-CAM JPEG frames for a job |
| `GET` | `/heatmap/{job_id}/{name}` | Stream a specific Grad-CAM heatmap overlay |
| `GET` | `/report/{job_id}?format=pdf\|html` | Download formatted forensic report (PDF or HTML) |
| `POST` | `/api/report/generate` | Generate structured grounded JSON report for a completed job |
| `GET` | `/api/report/{case_id}` | Fetch structured forensic report JSON (with on-demand fallback) |
| `POST` | `/api/rag/query` | Query the forensic knowledge base (`query`, `top_k`) |
| `POST` | `/api/rag/index` | Rebuild the RAG vector index across `rag/kb/` |
| `GET` | `/api/reports/presentation` | Download the X-Forge Forensics PowerPoint deck |
| `GET` | `/api/reports/metric-plots-pdf` | Download the evaluation plots PDF |
| `GET` | `/api/reports/rag-knowledge-pdf` | Download the compiled RAG knowledge base PDF |

---

## RAG Knowledge Base & Reporting

The reporting engine ([`rag/report_engine.py`](rag/report_engine.py)) uses a **4-level fallback architecture** (Full LLM+RAG → RAG-only template → Pure ML summary → Minimal fallback) and retrieves from **8 curated forensic reference documents** in [`rag/kb/`](rag/kb/):

| Document | Scope |
| :--- | :--- |
| `legal_framework_and_standards.md` | Legal admissibility & BSA 2023 Section 63 rules |
| `forensic_standards.md` | SWGDE & ISO/IEC 27037 handling practices |
| `digital_forensics.md` | Chain of custody, hashing, and evidence integrity |
| `deepfakes_and_synthesis.md` | Face-swap, reenactment, and lip-sync generation taxonomy |
| `image_video_forensics.md` | Spatial, compression, and boundary artifact analysis |
| `audio_forensics.md` | Acoustic & audio-visual desynchronization cues |
| `machine_learning_xai.md` | Model interpretability, Grad-CAM, and confidence caveats |
| `datasets_and_benchmarks.md` | Benchmark protocols and cross-dataset evaluation |

### Report Configuration (Environment Variables)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `llama` | LLM provider identifier |
| `LLM_MODEL` | `llama3.2:3b` | Ollama model tag |
| `LLM_API_URL` | `http://localhost:11434/api/generate` | Generation endpoint |
| `LLM_EMBED_URL` | `http://localhost:11434/api/embeddings` | Embeddings endpoint |
| `LLM_TIMEOUT` | `120` | Request timeout (seconds) |
| `RAG_TOP_K` | `4` | Retrieved knowledge chunks per report |
| `RAG_SIMILARITY_THRESHOLD` | `0.08` | Minimum cosine similarity cutoff |

---

## Project Structure

```text
X_FORGE/
├── api/                         # FastAPI backend, inference pipeline & SQLite store
│   ├── config.py                # Paths, thresholds, fusion weights & limits
│   ├── database.py              # Persistent SQLite job tracking
│   ├── inference.py             # Multi-stream singleton inference engine
│   ├── main.py                  # REST routes, static mount & report endpoints
│   ├── models.py                # Pydantic request/response schemas
│   ├── storage.py               # Upload persistence & SHA-256 hashing
│   └── tasks.py                 # Celery/Redis queue with ThreadPoolExecutor fallback
├── frontend/                    # Single-page forensic dashboard (index.html, app.js)
├── rag/                         # Retrieval-augmented forensic reporting engine
│   ├── kb/                      # 8 Markdown forensic & legal knowledge documents
│   ├── config.py                # Environment-driven LLM & RAG settings
│   ├── llm_client.py            # Local Ollama client
│   ├── report_engine.py         # Structured report orchestrator (4-level fallback)
│   ├── report_generator.py      # HTML & PDF forensic report renderer
│   ├── retriever.py             # Vector similarity retriever
│   └── vector_db.py             # Local chunk indexer & store
├── src/                         # Model definitions, preprocessing & XAI modules
│   ├── explain/                 # Grad-CAM visualization utilities
│   ├── models/                  # Visual, audio, SyncNet, BiLSTM & fusion modules
│   ├── preprocessing/           # MTCNN face/mouth extraction & audio utilities
│   └── training/                # EfficientNet-B0 training pipeline
├── runs/                        # Trained model checkpoints & evaluation JSONs
│   ├── multi_v1/                # Full-face EfficientNet-B0 (best.pt, results.json)
│   ├── mouth_v1/                # Mouth specialist EfficientNet-B0 (best.pt, results.json)
│   ├── bilstm_v1/               # BiLSTM temporal localizer (best.pt, results.json)
│   └── effb0_v1/                # FF++ baseline EfficientNet-B0 (best.pt, results.json)
├── auto_avsr/                   # Visual speech recognition Conformer (weights excluded)
├── reports/                     # Compiled PDFs, presentation deck & evaluation plots
├── samples/                     # Short real & Wav2Lip sample clips for quick testing
├── av_features.py               # Cross-modal NED / WER / CER / phonetic metrics
├── explain_video.py             # Frame sampling, smoothing & Grad-CAM helpers
├── my_lip.py                    # Auto-AVSR inference wrapper
├── generate_*.py                # Scripts to regenerate PDFs, plots & PPTX deck
├── requirements.txt             # Production Python dependencies
├── run.bat                      # Windows one-click launcher
└── start_api.py                 # Uvicorn server entrypoint
```

---

## Research Deliverables

Pre-generated documentation and presentation artifacts are bundled under [`reports/`](reports/):

| Artifact | Description |
| :--- | :--- |
| [`Research_Paper_Forensic_Metrics_Guide.pdf`](reports/Research_Paper_Forensic_Metrics_Guide.pdf) | Guide to forensic evaluation metrics & methodology |
| [`Research_Paper_Metric_Plots.pdf`](reports/Research_Paper_Metric_Plots.pdf) | Compiled benchmark visualizations (source PNGs in [`reports/plots/`](reports/plots/)) |
| [`X_Forge_Forensics_RAG_Knowledge_Base.pdf`](reports/X_Forge_Forensics_RAG_Knowledge_Base.pdf) | Exported forensic & legal RAG knowledge base |
| [`X_Forge_Forensics_Presentation.pptx`](reports/X_Forge_Forensics_Presentation.pptx) | Project presentation deck |

---

## Notes & Limitations

- Automated forensic scores are **probabilistic investigative leads**, not definitive proof of authenticity or tampering. Final determinations should be reviewed by qualified forensic examiners in accordance with applicable evidentiary standards (e.g., SWGDE, ISO/IEC 27037, BSA 2023).
- Subtle neural reenactment (e.g., `NeuralTextures`: 69.49% on `multi_v1`) and cross-dataset domain shifts remain active areas for improvement.
- The Auto-AVSR pretrained model (`vsr_trlrs2lrs3vox2avsp_base.pth`, 955 MB) is intentionally excluded from Git due to GitHub's 100 MB file-size limit; download it separately if you require Stream 3 visual lip-reading.

---

<div align="center">

Built for multimodal deepfake authentication, explainable forensics, and reproducible research.

</div>
