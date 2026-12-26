"""
Central configuration for the Phase 6 FastAPI backend.
All paths and tunable constants live here so nothing is hard-coded elsewhere.
"""
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# Roots
# ──────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ──────────────────────────────────────────────────────────────────────────────
# Model checkpoints
# ──────────────────────────────────────────────────────────────────────────────
FULLFACE_CKPT  = PROJECT_ROOT / "runs" / "multi_v1" / "best.pt"
MOUTH_CKPT     = PROJECT_ROOT / "runs" / "mouth_v1" / "best.pt"
AUTO_AVSR_DIR  = PROJECT_ROOT / "auto_avsr"
WHISPER_MODEL  = "small"          # openai-whisper model size

# ──────────────────────────────────────────────────────────────────────────────
# Inference hyperparameters (match values used during evaluation)
# ──────────────────────────────────────────────────────────────────────────────
STEP_SEC        = 0.25            # face-sampling interval (seconds)
SMOOTH_WINDOW   = 3               # moving-average window (samples)
THR             = 0.5             # fake-probability threshold for flagging
MIN_DUR         = 0.5             # minimum flagged-segment length (s)
TOP_K_GRADCAM   = 8               # how many Grad-CAM frames to save
FACE_SIZE       = 224             # crop resolution fed to full-face model
FACE_MARGIN     = 1.3
MTCNN_MIN_PROB  = 0.9
DET_BATCH       = 8
MOUTH_SIZE      = 192             # crop resolution fed to mouth model
AV_METRIC       = "ned"           # av_features metric (ned | wer | cer | phon)
AV_MIN_WORDS    = 3               # minimum audio words to score AV branch

# ──────────────────────────────────────────────────────────────────────────────
# Fusion weights (from fuse_scores.py logistic regression — update after cal)
# ──────────────────────────────────────────────────────────────────────────────
# Simple weighted average used when the calibrated LR model is absent.
# Weights: fullface, mouth, av  (must sum to 1)
FUSION_WEIGHTS = (0.55, 0.25, 0.20)

# ──────────────────────────────────────────────────────────────────────────────
# Storage / job tracking
# ──────────────────────────────────────────────────────────────────────────────
UPLOAD_DIR     = PROJECT_ROOT / "api" / "uploads"
RESULT_DIR     = PROJECT_ROOT / "api" / "results"
DB_PATH        = PROJECT_ROOT / "api" / "jobs.db"
MAX_UPLOAD_MB  = 500

# ──────────────────────────────────────────────────────────────────────────────
# Celery / Redis
# ──────────────────────────────────────────────────────────────────────────────
# If Redis is unavailable on Windows the worker falls back to a thread executor
# (CELERY_AVAILABLE = False path in tasks.py / main.py).
REDIS_URL      = "redis://localhost:6379/0"

# ──────────────────────────────────────────────────────────────────────────────
# Chain-of-custody  / model versioning
# ──────────────────────────────────────────────────────────────────────────────
API_VERSION    = "6.0.0"

# Create necessary directories
for _d in (UPLOAD_DIR, RESULT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
