#!/usr/bin/env python3
"""
Reusable Auto-AVSR visual speech recognition wrapper.
Loads the model and MediaPipe detectors ONCE at module load time.
"""
import argparse
import sys
from pathlib import Path
import torch
import torchvision

AUTO_AVSR_DIR = Path(__file__).resolve().parent / "auto_avsr"
if str(AUTO_AVSR_DIR) not in sys.path:
    sys.path.insert(0, str(AUTO_AVSR_DIR))

from lightning import ModelModule
from datamodule.transforms import VideoTransform
from preparation.detectors.mediapipe.detector import LandmarksDetector
from preparation.detectors.mediapipe.video_process import VideoProcess

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt_path = AUTO_AVSR_DIR / "pretrained_models" / "vsr_trlrs2lrs3vox2avsp_base.pth"

parser = argparse.ArgumentParser()
args, _ = parser.parse_known_args(args=[])
setattr(args, "modality", "video")
setattr(args, "pretrained_model_path", str(ckpt_path))
setattr(args, "ctc_weight", 0.1)

print(f"[my_lip] Loading Auto-AVSR VSR Conformer model on {device}...")
_landmarks_detector = LandmarksDetector()
_video_process = VideoProcess(convert_gray=False)
_video_transform = VideoTransform(subset="test")

_modelmodule = ModelModule(args)
_modelmodule.to(device)
_modelmodule.eval()
print("[my_lip] Auto-AVSR model ready.")


def lip_read(video_path: str, max_frames: int = 150) -> str:
    """Extract mouth ROI, transform, and beam-search transcribe visual speech (capped to max_frames for low latency)."""
    vframes, _, _ = torchvision.io.read_video(str(video_path), pts_unit="sec")
    vframes_np = vframes.numpy()
    if vframes_np.shape[0] == 0:
        return ""

    if vframes_np.shape[0] > max_frames:
        vframes_np = vframes_np[:max_frames]

    landmarks = _landmarks_detector(vframes_np)
    cropped_mouth = _video_process(vframes_np, landmarks)
    if cropped_mouth is None or len(cropped_mouth) == 0:
        return ""

    mouth_tensor = torch.tensor(cropped_mouth).permute((0, 3, 1, 2))  # (T, C, H, W)
    mouth_tensor = _video_transform(mouth_tensor)
    mouth_tensor = mouth_tensor.to(device)

    with torch.no_grad():
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            transcript = _modelmodule(mouth_tensor)

    return transcript.strip() if transcript else ""
