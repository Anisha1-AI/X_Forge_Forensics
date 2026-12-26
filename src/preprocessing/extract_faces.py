"""Cache face crops: 16 uniformly sampled frames/video -> (16,224,224,3) uint8 .npy

Run:  python -m src.preprocessing.extract_faces ffpp|fakeavceleb [--limit N]
Writes data_cache/faces/<hash>.npy and manifests/<name>_faces.csv (adds cache, ok).
Fallbacks: missing detection reuses the last box; no detection at all -> ok=0.
"""
import argparse
import hashlib
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "configs" / "paths.yaml"))
WORK = Path(CFG["work_dir"])
N_FRAMES, SIZE, MARGIN = 16, 224, 1.3
_det = None


def key(path: str) -> str:
    return hashlib.md5(path.encode()).hexdigest()[:12]


def _detector():
    global _det
    if _det is None:
        import mediapipe as mp
        _det = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    return _det


def read_frames(path, n=N_FRAMES):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        return []
    idxs = np.linspace(0, total - 1, n).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    return frames


def crop_face(frame, box):
    h, w = frame.shape[:2]
    cx, cy, bw, bh = box
    s = max(bw, bh) * MARGIN / 2
    x0, x1 = int(max(cx - s, 0)), int(min(cx + s, w))
    y0, y1 = int(max(cy - s, 0)), int(min(cy + s, h))
    face = frame[y0:y1, x0:x1]
    face = cv2.resize(face, (SIZE, SIZE))
    return cv2.cvtColor(face, cv2.COLOR_BGR2RGB)


def process(path):
    out = WORK / "faces" / f"{key(path)}.npy"
    if out.exists():
        return path, str(out), 1, 1.0
    frames = read_frames(path)
    if len(frames) < 4:
        return path, "", 0, 0.0
    det = _detector()
    boxes, detected = [], 0
    for f in frames:
        h, w = f.shape[:2]
        res = det.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if res.detections:
            # largest face
            bb = max(res.detections, key=lambda d: d.location_data.relative_bounding_box.width)
            r = bb.location_data.relative_bounding_box
            boxes.append(((r.xmin + r.width / 2) * w, (r.ymin + r.height / 2) * h, r.width * w, r.height * h))
            detected += 1
        else:
            boxes.append(None)
    if detected == 0:
        return path, "", 0, 0.0
    last = next(b for b in boxes if b is not None)
    crops = []
    for f, b in zip(frames, boxes):
        last = b if b is not None else last
        crops.append(crop_face(f, last))
    while len(crops) < N_FRAMES:  # pad short reads by repeating last frame
        crops.append(crops[-1])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.stack(crops).astype(np.uint8))
    return path, str(out), 1, detected / len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["ffpp", "fakeavceleb"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    mdir = WORK / "manifests"
    df = pd.read_csv(mdir / f"{a.name}.csv")
    if a.limit:
        df = df.head(a.limit)
    with Pool(a.workers) as p:
        res = list(tqdm(p.imap(process, df.path.tolist()), total=len(df)))
    r = pd.DataFrame(res, columns=["path", "cache", "ok", "det_rate"])
    df = df.merge(r, on="path")
    df.to_csv(mdir / f"{a.name}_faces.csv", index=False)
    print(f"ok={df.ok.sum()}/{len(df)}  mean detection rate={df.det_rate.mean():.2f}")


if __name__ == "__main__":
    main()
