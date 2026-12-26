#!/usr/bin/env python3
"""
Frame extraction + face cropping for FaceForensics++ (c23) -> EfficientNet-B0.

Layouts supported (videos are searched recursively):
  A) ROOT/original/*.mp4, ROOT/Deepfakes/*.mp4, ROOT/Face2Face/*.mp4 ...
  B) ROOT/original_sequences/youtube/c23/videos, ROOT/manipulated_sequences/<M>/c23/videos

Output:
  OUT/<split>/<real|fake>/<Method>/<video>_f<frameidx>.jpg
  OUT/manifest.csv  (path, split, label, method, video)

Features:
- Disjoint-Set / Union-Find transitive pair mapping to guarantee NO actor leakage across splits.
- Keyframe seek with bounds check.
- Batched MTCNN inference safe for 4GB VRAM.
- Skips unconfident face detections.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm

METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures",
           "FaceShifter", "DeepFakeDetection"]
DET_MAX_SIDE = 640


# ----------------------------------------------------------------- splits
def load_official_splits(split_dir):
    mapping = {}
    for split in ("train", "val", "test"):
        sp_file = Path(split_dir) / f"{split}.json"
        if not sp_file.exists():
            print(f"[WARN] {sp_file} not found - those videos will use hash split")
            continue
        with open(sp_file) as f:
            for pair in json.load(f):
                a, b = pair[0], pair[1]
                for vid in (a, b, f"{a}_{b}", f"{b}_{a}"):
                    mapping[vid] = split
    return mapping


def build_pair_map(videos):
    """
    Connected-components / Union-Find over identity pairs.
    If '003' is paired with '040', and '040' is paired with '125',
    all of them map to the same root cluster key.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    for p, label, _ in videos:
        s = p.stem
        if label == "fake" and "__" not in s and s.count("_") == 1:
            parts = s.split("_")
            union(parts[0], parts[1])

    return {k: find(k) for k in parent}


def hash_split(stem, pair_map):
    first = stem.split("_")[0]
    key = pair_map.get(first, first)
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def get_split(stem, mapping, pair_map):
    if mapping and stem in mapping:
        return mapping[stem]
    return hash_split(stem, pair_map)


# ------------------------------------------------------------ video / face
def read_frames(video_path, n_frames):
    """Seek to evenly spaced frames."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    wanted = np.linspace(0, max(0, total - 1), min(n_frames, total), dtype=int)
    frames = []
    for idx in wanted:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append((int(idx), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def detect_faces_batched(mtcnn, rgb_frames, min_prob, batch_size=8):
    """Largest confident face per frame (original coords) or None. Batched to avoid OOM."""
    out = []
    for i in range(0, len(rgb_frames), batch_size):
        chunk = rgb_frames[i : i + batch_size]
        small, scales = [], []
        for fr in chunk:
            h, w = fr.shape[:2]
            s = min(1.0, DET_MAX_SIDE / max(h, w))
            img = cv2.resize(fr, (int(w * s), int(h * s))) if s < 1.0 else fr
            small.append(Image.fromarray(img))
            scales.append(s)

        boxes_list, probs_list = mtcnn.detect(small)
        if boxes_list is None:
            out.extend([None] * len(chunk))
            continue

        for boxes, probs, s in zip(boxes_list, probs_list, scales):
            if boxes is None:
                out.append(None)
                continue
            best, best_area = None, 0
            for b, p in zip(boxes, probs):
                if p is None or p < min_prob:
                    continue
                area = (b[2] - b[0]) * (b[3] - b[1])
                if area > best_area:
                    best, best_area = b, area
            out.append(None if best is None else best / s)
    return out


def crop_face(frame, box, margin, size):
    h, w = frame.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(box[2] - box[0], box[3] - box[1]) * margin
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x2, y2 = int(round(cx + side / 2)), int(round(cy + side / 2))
    pl, pt = max(0, -x1), max(0, -y1)
    pr, pb = max(0, x2 - w), max(0, y2 - h)
    if pl or pt or pr or pb:
        frame = cv2.copyMakeBorder(frame, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)
        x1, x2, y1, y2 = x1 + pl, x2 + pl, y1 + pt, y2 + pt
    face = frame[y1:y2, x1:x2]
    return cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA)


def collect_videos(root, methods):
    items = []  # (path, label, method)
    for d in (root / "original",
              root / "original_sequences" / "youtube" / "c23" / "videos"):
        if d.is_dir():
            items += [(p, "real", "original") for p in sorted(d.rglob("*.mp4"))]
    for m in methods:
        for d in (root / m, root / "manipulated_sequences" / m / "c23" / "videos"):
            if d.is_dir():
                items += [(p, "fake", m) for p in sorted(d.rglob("*.mp4"))]
    return items


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/forensic/FaceForensics++_C23", help="FF++ root directory")
    ap.add_argument("--out", default="D:/NEW_FORENISC/data_cache/ffpp_faces_jpg", help="Output directory")
    ap.add_argument("--splits_dir", default=None, help="dir with train/val/test.json")
    ap.add_argument("--methods", nargs="+", default=METHODS[:5], choices=METHODS)
    ap.add_argument("--frames_real", type=int, default=50, help="frames per real video")
    ap.add_argument("--frames_fake", type=int, default=10, help="frames per fake video")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--margin", type=float, default=1.3)
    ap.add_argument("--min_prob", type=float, default=0.9)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--det_batch", type=int, default=8, help="lower if GPU OOM")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mapping = load_official_splits(args.splits_dir) if args.splits_dir else None
    mtcnn = MTCNN(keep_all=True, device=args.device, post_process=False)

    videos = collect_videos(root, args.methods)
    print(f"Total videos found: {len(videos)}  (device: {args.device})")
    if not videos:
        raise SystemExit("No .mp4 files found - check --root and folder names.")
    pair_map = build_pair_map(videos)

    rows, skipped_videos, no_face = [], 0, 0
    for vpath, label, method in tqdm(videos, desc="Preprocessing FF++"):
        stem = vpath.stem
        split = get_split(stem, mapping, pair_map)
        n = args.frames_real if label == "real" else args.frames_fake
        frames = read_frames(vpath, n)
        if not frames:
            skipped_videos += 1
            continue
        boxes = detect_faces_batched(mtcnn, [f for _, f in frames],
                                     args.min_prob, args.det_batch)

        dest = out / split / label / method
        dest.mkdir(parents=True, exist_ok=True)
        for (idx, frame), box in zip(frames, boxes):
            if box is None:
                no_face += 1
                continue
            face = crop_face(frame, box, args.margin, args.size)
            fpath = dest / f"{stem}_f{idx:05d}.jpg"
            cv2.imwrite(str(fpath), cv2.cvtColor(face, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            rows.append((str(fpath.relative_to(out)), split, label, method, stem))

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "split", "label", "method", "video"])
        w.writerows(rows)
    print(f"Done. Saved {len(rows)} crops | {no_face} frames without confident face | "
          f"{skipped_videos} unreadable videos | manifest: {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
