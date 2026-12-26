"""Audio-visual sync with pretrained SyncNet (VGG, syncnet_v2) on FakeAVCeleb.

python -m src.preprocessing.extract_sync [--limit N]
Per video: first <=100 frames (25 fps) -> static face crop (median of 3 detections) 224x224 BGR,
MFCC(13) of the matching audio -> SyncNet lip/audio embeddings -> distance curve over
+-15 frame shifts.  Outputs: offset, confidence (median dist - min dist), min dist, mean dist.
Low confidence / large |offset| => audio-visual mismatch.
Writes manifests/fakeavceleb_sync.csv
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from python_speech_features import mfcc
from tqdm import tqdm

from src.models.syncnet_arch import S

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(yaml.safe_load(open(ROOT / "configs" / "paths.yaml"))["work_dir"])
VSHIFT, MAXF = 15, 100


def load_model(dev="cuda"):
    m = S()
    m.load_state_dict(torch.load(ROOT / "checkpoints" / "syncnet" / "syncnet_v2.model", map_location="cpu", weights_only=True))
    return m.to(dev).eval()


def read_clip(path, det):
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < MAXF:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if len(frames) < 12:
        return None
    boxes = []
    for i in (0, len(frames) // 2, len(frames) - 1):
        f = frames[i]
        h, w = f.shape[:2]
        r = det.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if r.detections:
            b = max(r.detections, key=lambda d: d.location_data.relative_bounding_box.width).location_data.relative_bounding_box
            boxes.append(((b.xmin + b.width / 2) * w, (b.ymin + b.height / 2) * h, max(b.width * w, b.height * h)))
    if not boxes:
        return None
    cx, cy, s = np.median(np.array(boxes), 0)
    s = s * 1.3 / 2
    out = []
    for f in frames:
        h, w = f.shape[:2]
        c = f[int(max(cy - s, 0)):int(min(cy + s, h)), int(max(cx - s, 0)):int(min(cx + s, w))]
        out.append(cv2.resize(c, (224, 224)))
    return np.stack(out)  # (T,224,224,3) BGR


def read_audio(path, secs):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-t", f"{secs:.2f}", "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, dtype=np.int16)


@torch.no_grad()
def evaluate(model, frames, audio, dev="cuda"):
    mf = mfcc(audio, 16000).T.astype(np.float32)  # (13, N), 100 frames/s
    cct = torch.from_numpy(mf)[None, None]
    im = torch.from_numpy(frames.astype(np.float32)).permute(3, 0, 1, 2)[None]  # (1,3,T,H,W)
    last = min(im.shape[2] - 5, (cct.shape[3] - 20) // 4 + 1)
    if last < 8:
        return None
    lip, aud = [], []
    for i in range(0, last, 20):
        idx = range(i, min(last, i + 20))
        lip.append(model.forward_lip(torch.cat([im[:, :, v:v + 5] for v in idx]).to(dev)).cpu())
        aud.append(model.forward_aud(torch.cat([cct[:, :, :, v * 4:v * 4 + 20] for v in idx]).to(dev)).cpu())
    f1, f2 = torch.cat(lip), torch.cat(aud)
    f2p = F.pad(f2, (0, 0, VSHIFT, VSHIFT))
    d = torch.stack([F.pairwise_distance(f1[i:i + 1].repeat(2 * VSHIFT + 1, 1), f2p[i:i + 2 * VSHIFT + 1]) for i in range(len(f1))], 1)
    md = d.mean(1)
    mn, mi = md.min(0)
    return {"offset": int(VSHIFT - mi), "conf": float(md.median() - mn), "min_dist": float(mn), "mean_dist": float(md.mean()),
            "zero_dist": float(md[VSHIFT])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import mediapipe as mp
    det = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    model = load_model()
    df = pd.read_csv(WORK / "manifests" / "fakeavceleb.csv")
    if a.limit:
        df = df.head(a.limit)
    rows = []
    for p in tqdm(df.path):
        r = {"path": p, "sync_ok": 0}
        try:
            fr = read_clip(p, det)
            if fr is not None:
                au = read_audio(p, len(fr) / 25 + 0.2)
                res = evaluate(model, fr, au) if len(au) > 8000 else None
                if res:
                    r.update(res)
                    r["sync_ok"] = 1
        except Exception as e:
            print("ERR", p, e)
        rows.append(r)
    out = df.merge(pd.DataFrame(rows), on="path")
    out.to_csv(WORK / "manifests" / "fakeavceleb_sync.csv", index=False)
    print("ok", int(out.sync_ok.sum()), "/", len(out))
    if a.limit == 0:
        from sklearn.metrics import roc_auc_score
        o = out[out.sync_ok == 1]
        for name, lab in [("any_fake", o.label), ("aud_fake", o.aud_fake), ("vid_fake", o.vid_fake)]:
            print(f"AUC(-conf) vs {name}: {roc_auc_score(lab, -o.conf):.3f}")
        print(o.groupby("type")[["offset", "conf", "min_dist"]].agg(["mean", "median"]).round(2))


if __name__ == "__main__":
    main()
