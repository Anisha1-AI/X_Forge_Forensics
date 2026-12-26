# X-Forge Forensics: Multimodal Synthetic Media Authentication

An enterprise-grade digital forensics pipeline for deepfake video detection and grounded legal report generation.

---

## Architecture Overview

1. **Multi-Stream Forensic Detection Pipeline**:
   * **Stream 1 (Full-Face Spatial)**: EfficientNet-B0 backbone evaluating global face manipulation, blending boundaries, and synthetic textures.
   * **Stream 2 (Perioral / Mouth Specialist)**: Dedicated $192 \times 192$ perioral ROI detector neutralizing Wav2Lip and speech-driven lip-sync artifacts.
   * **Stream 3 (Audio-Visual Alignment)**: Cross-modal phonetic consistency matching Auto-AVSR visual Conformer lip-reading against OpenAI Whisper speech transcripts.
   * **Stream 4 (BiLSTM Temporal Localizer & XAI)**: Bidirectional LSTM modeling sequence inconsistencies across time, accompanied by Grad-CAM visual heatmaps.

2. **RAG Knowledge Base & Legal Grounding**:
   * Vector-indexed retrieval of SWGDE, ISO/IEC 27037, and Bharatiya Sakshya Adhiniyam (BSA) 2023 Section 63 digital evidence rules.

3. **Llama 3.2 Generative Reporting Engine**:
   * Local Ollama (`llama3.2:3b`) grounded report synthesis formatted to an 11-section forensic schema.

---

## Quick Start

### 1. Prerequisites
* Python 3.11 (recommended)
* (Optional) NVIDIA GPU with CUDA 12.1+ support
* (Optional for RAG reports) [Ollama](https://ollama.com/) with `ollama run llama3.2:3b`

### 2. Installation
```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# Install PyTorch with CUDA (or CPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install requirements
pip install -r requirements.txt
```

### 3. Launch the Application
Double-click `run.bat` or run:
```powershell
python start_api.py
```

* **Web UI Dashboard**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
* **Interactive API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## Project Structure

```
X_Forge_Forensics/
├── api/                   # FastAPI backend, endpoints, inference pipeline & SQLite job queue
│   ├── config.py          # Central paths and tunable thresholds
│   ├── inference.py       # Multi-stream scoring pipeline
│   ├── main.py            # API server and static route mounting
│   └── database.py        # SQLite persistent job store
├── frontend/              # Web application interface
│   ├── index.html         # Single-page dashboard
│   └── app.js             # Client state, upload & results visualizer
├── rag/                   # RAG knowledge base & Llama 3.2 report engine
│   ├── kb/                # Markdown forensic knowledge corpus (8 standards)
│   ├── retriever.py       # TF-IDF & Cosine retrieval
│   └── report_engine.py   # Llama 3.2 report synthesis
├── runs/                  # Model checkpoints
│   ├── multi_v1/          # Full-face EfficientNet-B0 (best.pt)
│   ├── mouth_v1/          # Perioral specialist EfficientNet-B0 (best.pt)
│   └── bilstm_v1/         # BiLSTM temporal sequence model (best.pt)
├── auto_avsr/             # Auto-AVSR visual speech recognition Conformer model
├── reports/               # Research paper evaluation plots, metrics guides & presentation
├── requirements.txt       # Production dependencies
├── run.bat                # Windows one-click server launcher
└── start_api.py           # Python server runner
```
