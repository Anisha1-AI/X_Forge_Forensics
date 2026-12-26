"""
Core inference engine for Phase 6.

Wraps the three existing inference pipelines:
  1. Full-face model  (explain_video.py helpers + runs/multi_v1/best.pt)
  2. Mouth model      (runs/mouth_v1/best.pt, 192×192 crops)
  3. Audio-Visual NED (my_lip.py + openai-whisper → av_features.py metrics())

BiLSTM Temporal Localizer (optional enhancement):
  When runs/bilstm_v1/best.pt exists, the _score_stream() function uses
  it to refine per-frame suspicious-interval detection with a trained
  BiLSTM rather than the simpler 3-sample moving-average heuristic.
  If the checkpoint is missing the system falls back gracefully.

All heavy models are loaded ONCE at import time (singletons).
Call run_inference(video_path, job_id) -> dict to score a single video.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN
from torchvision import transforms

# ── ensure project root and src subpackages are on sys.path ──
_ROOT = Path(__file__).resolve().parent.parent
for _p in [_ROOT, _ROOT / "src", _ROOT / "src" / "training", _ROOT / "src" / "preprocessing"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from train_effb0 import MEAN, STD, build_model           # noqa: E402
except ImportError:
    from src.training.train_effb0 import MEAN, STD, build_model

try:
    from preprocess_ffpp import crop_face, detect_faces_batched  # noqa: E402
except ImportError:
    from src.preprocessing.preprocess_ffpp_mtcnn import crop_face, detect_faces_batched
from explain_video import (                               # noqa: E402
    extract_face_samples, score_crops, smooth,
    find_segments, gradcam, overlay,
)
from av_features import metrics as _av_metrics_fn, norm as av_norm  # noqa: E402

# ── BiLSTM temporal localizer (optional — graceful fallback if missing) ──
from src.models.bilstm_temporal import (              # noqa: E402
    BiLSTMTemporalLocalizer,
    bilstm_find_segments,
)


def av_metrics(lip: str, aud: str) -> dict:
    """Wrapper: call av_features.metrics with use_phon=False."""
    try:
        import jellyfish as _jf  # noqa: F401
        use_phon = True
    except ImportError:
        use_phon = False
    return _av_metrics_fn(lip, aud, use_phon)

import api.config as CFG
from api.storage import gradcam_dir, sha256_of_file       # noqa: E402


# ──────────────────────────────────────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ──────────────────────────────────────────────────────────────────────────────
# Model singletons — loaded at module import
# ──────────────────────────────────────────────────────────────────────────────
print("[inference] Loading MTCNN …")
_MTCNN = MTCNN(keep_all=True, device=str(DEVICE), post_process=False)

print("[inference] Loading full-face model …")
_FULLFACE_MODEL = build_model().to(DEVICE)
_FULLFACE_MODEL.load_state_dict(
    torch.load(CFG.FULLFACE_CKPT, map_location=DEVICE, weights_only=True)
)
_FULLFACE_MODEL.eval()

print("[inference] Loading mouth model …")
_MOUTH_MODEL = build_model().to(DEVICE)   # same EfficientNet-B0 architecture
_MOUTH_MODEL.load_state_dict(
    torch.load(CFG.MOUTH_CKPT, map_location=DEVICE, weights_only=True)
)
_MOUTH_MODEL.eval()

print("[inference] Loading Whisper …")
import whisper as _whisper_mod                           # noqa: E402
_WHISPER = _whisper_mod.load_model(CFG.WHISPER_MODEL)

# Lazy-import Auto-AVSR (loads heavy Conformer); set to None if unavailable
_LIP_READER = None
try:
    import my_lip as _my_lip                             # noqa: E402
    _LIP_READER = _my_lip.lip_read
    print("[inference] Auto-AVSR lip reader ready.")
except Exception as _e:
    print(f"[inference] WARNING: Auto-AVSR unavailable — AV branch disabled. ({_e})")

print("[inference] All models ready.")


# ──────────────────────────────────────────────────────────────────────────────
# BiLSTM Temporal Localizer — optional, loaded lazily at import time
# ──────────────────────────────────────────────────────────────────────────────
_BILSTM_MODEL: BiLSTMTemporalLocalizer | None = None
_BILSTM_CKPT  = _ROOT / "runs" / "bilstm_v1" / "best.pt"

if _BILSTM_CKPT.exists():
    try:
        print("[inference] Loading BiLSTM temporal localizer …")
        _BILSTM_MODEL = BiLSTMTemporalLocalizer.load(str(_BILSTM_CKPT), device=DEVICE)
        print("[inference] BiLSTM ready — enhanced temporal segmentation active.")
    except Exception as _bilstm_err:
        print(f"[inference] WARNING: BiLSTM load failed ({_bilstm_err}). "
              "Falling back to moving-average segmentation.")
        _BILSTM_MODEL = None
else:
    print(f"[inference] BiLSTM checkpoint not found at {_BILSTM_CKPT}. "
          "Using moving-average segmentation (run train_bilstm.py to train).")


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint SHA-256 (for chain-of-custody)
# ──────────────────────────────────────────────────────────────────────────────
def _ckpt_sha256(path: Path) -> str:
    return sha256_of_file(path)


_FULLFACE_CKPT_SHA = _ckpt_sha256(CFG.FULLFACE_CKPT)
_MOUTH_CKPT_SHA    = _ckpt_sha256(CFG.MOUTH_CKPT)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
_TRANSFORM_FULLFACE = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

_TRANSFORM_MOUTH = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


# ──────────────────────────────────────────────────────────────────────────────
# EfficientNet embedding extractor (1280-d avgpool hook) used by BiLSTM
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _extract_embeddings(
    model: torch.nn.Module,
    crops: list,
    tfm: transforms.Compose,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Extract 1280-dim EfficientNet-B0 pooled embeddings for a list of face crops.

    Parameters
    ----------
    model      : EfficientNet-B0 (build_model() architecture)
    crops      : list of (H, W, 3) uint8 RGB arrays or None (no-face frames)
    tfm        : preprocessing transform
    batch_size : images to push through GPU at once

    Returns
    -------
    embs : (T, 1280) float32 numpy — NaN rows where crop is None
    """
    T = len(crops)
    embs = np.full((T, 1280), np.nan, dtype=np.float32)

    # Pre-filter valid indices
    valid_idx = [i for i, c in enumerate(crops) if c is not None]
    if not valid_idx:
        return embs

    # Register forward hook on avgpool to capture 1280-d features
    _feats: list[torch.Tensor] = []

    def _hook(module, inp, out):  # noqa: ANN001
        _feats.append(out.flatten(1).detach().cpu().float())

    hook_handle = model.avgpool.register_forward_hook(_hook)

    model.eval()
    try:
        for start in range(0, len(valid_idx), batch_size):
            batch_vi = valid_idx[start : start + batch_size]
            imgs = []
            for vi in batch_vi:
                from PIL import Image as _PILImage
                pil = _PILImage.fromarray(crops[vi])
                imgs.append(tfm(pil))
            x = torch.stack(imgs).to(DEVICE)
            _feats.clear()
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                model(x)                              # triggers hook
            if _feats:
                batch_embs = _feats[0].numpy()        # (B, 1280)
                for local_i, vi in enumerate(batch_vi):
                    embs[vi] = batch_embs[local_i]
    finally:
        hook_handle.remove()

    return embs


def _score_stream(
    video_path: Path,
    model: torch.nn.Module,
    size: int,
    margin: float,
    top_k_gradcam: int,
    job_id: str,
    prefix: str,
) -> dict[str, Any]:
    """
    Score one stream (full-face or mouth).

    When a trained BiLSTM checkpoint is available (_BILSTM_MODEL is not None),
    per-frame embeddings are extracted and fed through the BiLSTM to obtain
    refined per-frame fake probabilities and precise suspicious intervals.
    If the checkpoint is missing, the system falls back to the original
    moving-average → find_segments() heuristic transparently.

    Returns score dict + saves Grad-CAMs.
    """
    times, crops, fps = extract_face_samples(
        video_path, CFG.STEP_SEC, _MTCNN, size,
        margin, CFG.MTCNN_MIN_PROB, CFG.DET_BATCH,
    )
    n_face = sum(c is not None for c in crops)
    if n_face == 0:
        return {
            "mean_prob": float("nan"), "median_prob": float("nan"),
            "top30_prob": float("nan"), "max_prob": float("nan"),
            "n_samples": len(crops), "n_face": 0,
            "flagged_segments": [], "gradcam_files": [],
            "temporal_method": "none",
        }

    # ── Frame-level probabilities (EfficientNet-B0) ───────────────────────
    probs = score_crops(model, crops, DEVICE)   # (T,) with NaN for no-face

    # ── Temporal segmentation: BiLSTM (preferred) or moving-average ──────
    temporal_method: str
    if _BILSTM_MODEL is not None:
        try:
            # Extract 1280-d embeddings via forward hook
            tfm = _TRANSFORM_FULLFACE if size >= 192 else _TRANSFORM_MOUTH
            embs = _extract_embeddings(model, crops, tfm)      # (T, 1280)

            # Replace NaN embedding rows with zeros (no-face frames)
            nan_mask = np.isnan(embs).any(axis=1)
            embs[nan_mask] = 0.0

            # BiLSTM inference → per-frame refined probabilities
            bilstm_probs = _BILSTM_MODEL.predict_sequence(embs, device=str(DEVICE))

            # Merge: use BiLSTM probs where face was detected, else NaN
            final_probs = bilstm_probs.copy()
            final_probs[nan_mask] = np.nan

            segs = bilstm_find_segments(
                times, final_probs,
                threshold=CFG.THR,
                min_dur=CFG.MIN_DUR,
                step_sec=CFG.STEP_SEC,
            )
            # Use BiLSTM probs for all subsequent statistics too
            probs = final_probs
            temporal_method = "bilstm"
            print(f"[bilstm] {prefix}: BiLSTM found {len(segs)} segment(s).")
        except Exception as _be:
            print(f"[bilstm] WARNING: BiLSTM inference failed ({_be}). Falling back.")
            sm   = smooth(probs, CFG.SMOOTH_WINDOW)
            segs = find_segments(times, sm, CFG.THR, CFG.STEP_SEC, CFG.MIN_DUR)
            temporal_method = "moving_average_fallback"
    else:
        sm   = smooth(probs, CFG.SMOOTH_WINDOW)
        segs = find_segments(times, sm, CFG.THR, CFG.STEP_SEC, CFG.MIN_DUR)
        temporal_method = "moving_average"

    valid = probs[~np.isnan(probs)]
    k = max(1, int(len(valid) * 0.3))
    mean_p   = float(np.nanmean(probs))
    median_p = float(np.nanmedian(probs))
    top30_p  = float(np.sort(valid)[-k:].mean()) if len(valid) >= k else mean_p
    max_p    = float(np.nanmax(probs))

    # ── Grad-CAM for top-k frames ──────────────────────────────────────────
    gradcam_files: list[str] = []
    if top_k_gradcam > 0:
        gdir = gradcam_dir(job_id)
        valid_idx = np.where(~np.isnan(probs))[0]
        top_idx   = valid_idx[np.argsort(probs[valid_idx])[-top_k_gradcam:][::-1]]
        model.train()   # Grad-CAM needs grads; re-enable
        for rank, idx in enumerate(top_idx):
            crop = crops[idx]
            if crop is None:
                continue
            try:
                cam  = gradcam(model, crop, DEVICE)
                over = overlay(crop, cam)
                fname = f"{prefix}_rank{rank:02d}_t{times[idx]:.2f}s_p{probs[idx]:.3f}.jpg"
                fpath = gdir / fname
                cv2.imwrite(str(fpath),
                            cv2.cvtColor(over, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                gradcam_files.append(str(fpath))
            except Exception:
                pass
        model.eval()

    return {
        "mean_prob":        round(mean_p,   4),
        "median_prob":      round(median_p, 4),
        "top30_prob":       round(top30_p,  4),
        "max_prob":         round(max_p,    4),
        "n_samples":        int(len(crops)),
        "n_face":           int(n_face),
        "flagged_segments": segs,
        "gradcam_files":    gradcam_files,
        "temporal_method":  temporal_method,
    }


def _score_av(video_path: Path) -> dict[str, Any]:
    """Run Audio-Visual NED branch. Returns av scores dict."""
    if _LIP_READER is None:
        return {"available": False, "error": "Auto-AVSR not loaded"}

    try:
        lip_text = _LIP_READER(str(video_path))
    except Exception as e:
        return {"available": False, "error": f"lip_read failed: {e}"}

    try:
        result = _WHISPER.transcribe(str(video_path), language="en",
                                     no_speech_threshold=0.6,
                                     compression_ratio_threshold=2.4)
        audio_text = result.get("text", "")
    except Exception as e:
        return {"available": False, "error": f"Whisper failed: {e}"}

    try:
        m = av_metrics(av_norm(lip_text), av_norm(audio_text))  # wrapper handles use_phon
        return {
            "available":  True,
            "ned":        round(float(m["ned"]),  4) if not np.isnan(m["ned"])  else None,
            "wer":        round(float(m["wer"]),  4) if not np.isnan(m["wer"])  else None,
            "cer":        round(float(m["cer"]),  4) if not np.isnan(m["cer"])  else None,
            "lip_text":   lip_text,
            "audio_text": audio_text,
            "error":      None,
        }
    except Exception as e:
        return {"available": False, "error": f"av_metrics failed: {e}"}


def _fuse(ff_score: float | None, mo_score: float | None, av_ned: float | None) -> float | None:
    """Simple weighted average fusion (weights from CFG.FUSION_WEIGHTS)."""
    wff, wmo, wav = CFG.FUSION_WEIGHTS
    scores, weights = [], []
    if ff_score is not None and not np.isnan(ff_score):
        scores.append(ff_score); weights.append(wff)
    if mo_score is not None and not np.isnan(mo_score):
        scores.append(mo_score); weights.append(wmo)
    if av_ned is not None and not np.isnan(av_ned):
        scores.append(av_ned); weights.append(wav)
    if not scores:
        return None
    total_w = sum(weights)
    fused   = sum(s * w for s, w in zip(scores, weights)) / total_w
    return round(float(fused), 4)


def _verdict(fused: float | None) -> str:
    if fused is None:
        return "UNCERTAIN"
    if fused >= CFG.THR + 0.1:
        return "FAKE"
    if fused <= CFG.THR - 0.1:
        return "REAL"
    return "UNCERTAIN"


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────
def run_inference(video_path: Path, job_id: str, sha256: str) -> dict[str, Any]:
    """
    Run the full forensic pipeline on *video_path*.
    Returns a dict matching the ForensicResult schema.
    Raises on unrecoverable error so the caller can set job status = failed.
    """
    t_start = datetime.datetime.utcnow().isoformat() + "Z"

    # 1. Full-face stream
    print(f"[inference:{job_id}] Scoring full-face stream …")
    ff = _score_stream(
        video_path, _FULLFACE_MODEL,
        CFG.FACE_SIZE, CFG.FACE_MARGIN,
        CFG.TOP_K_GRADCAM, job_id, "ff",
    )

    # 2. Mouth stream
    print(f"[inference:{job_id}] Scoring mouth stream …")
    mo = _score_stream(
        video_path, _MOUTH_MODEL,
        CFG.MOUTH_SIZE, CFG.FACE_MARGIN,
        CFG.TOP_K_GRADCAM, job_id, "mo",
    )

    # 3. Audio-Visual NED
    print(f"[inference:{job_id}] Running AV branch …")
    av = _score_av(video_path)

    t_end = datetime.datetime.utcnow().isoformat() + "Z"

    # 4. Fusion — use top30_prob (robust against non-manipulated frames/head turns)
    ff_p  = ff["top30_prob"] if not np.isnan(ff["top30_prob"]) else ff["mean_prob"]
    mo_p  = mo["top30_prob"] if not np.isnan(mo["top30_prob"]) else mo["mean_prob"]
    av_n  = av.get("ned")
    fused = _fuse(ff_p, mo_p, av_n)

    # Combine flagged segments from both visual streams
    all_segs = sorted(
        ff["flagged_segments"] + mo["flagged_segments"],
        key=lambda s: s["start_s"],
    )

    # Chain-of-custody record
    custody = {
        "sha256":               sha256,
        "received_at":          t_start,
        "inference_start":      t_start,
        "inference_end":        t_end,
        "fullface_ckpt_sha256": _FULLFACE_CKPT_SHA,
        "mouth_ckpt_sha256":    _MOUTH_CKPT_SHA,
        "api_version":          CFG.API_VERSION,
        "model_versions": {
            "fullface_ckpt": str(CFG.FULLFACE_CKPT),
            "mouth_ckpt":    str(CFG.MOUTH_CKPT),
            "whisper":       CFG.WHISPER_MODEL,
            "auto_avsr":     str(CFG.AUTO_AVSR_DIR / "pretrained_models"
                                 / "vsr_trlrs2lrs3vox2avsp_base.pth"),
        },
    }

    result = {
        "job_id":   job_id,
        "filename": video_path.name,
        "status":   "done",
        "verdict":  _verdict(fused),
        "confidence":  fused,
        "fused_score": fused,

        "fullface": {
            "mean_prob":        ff["mean_prob"],
            "median_prob":      ff["median_prob"],
            "top30_prob":       ff["top30_prob"],
            "max_prob":         ff["max_prob"],
            "n_samples":        ff["n_samples"],
            "n_face":           ff["n_face"],
            "flagged_segments": ff["flagged_segments"],
            "temporal_method":  ff.get("temporal_method", "unknown"),
        },
        "mouth": {
            "mean_prob":        mo["mean_prob"],
            "median_prob":      mo["median_prob"],
            "top30_prob":       mo["top30_prob"],
            "max_prob":         mo["max_prob"],
            "n_samples":        mo["n_samples"],
            "n_face":           mo["n_face"],
            "flagged_segments": mo["flagged_segments"],
            "temporal_method":  mo.get("temporal_method", "unknown"),
        },
        "av": av,

        "n_gradcam_frames":   len(ff["gradcam_files"]) + len(mo["gradcam_files"]),
        "flagged_segments":   all_segs,
        "bilstm_active":      _BILSTM_MODEL is not None,
        "chain_of_custody":   custody,
        "error":              None,
    }
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Health / version info (called from /health endpoint without GPU work)
# ──────────────────────────────────────────────────────────────────────────────
def model_info() -> dict[str, Any]:
    return {
        "fullface_ckpt": str(CFG.FULLFACE_CKPT),
        "fullface_ckpt_sha256": _FULLFACE_CKPT_SHA,
        "mouth_ckpt":    str(CFG.MOUTH_CKPT),
        "mouth_ckpt_sha256": _MOUTH_CKPT_SHA,
        "whisper_model": CFG.WHISPER_MODEL,
        "auto_avsr_available": _LIP_READER is not None,
        "bilstm_active": _BILSTM_MODEL is not None,
        "bilstm_ckpt":   str(_BILSTM_CKPT),
        "device": str(DEVICE),
    }
