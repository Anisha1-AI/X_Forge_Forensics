#!/usr/bin/env python3
"""
Per-video explanation: fake-probability timeline, suspicious time segments and
Grad-CAM heatmaps from the trained EfficientNet-B0.

Put next to preprocess_ffpp.py and train_effb0.py (reuses their helpers).

  python explain_video.py --video "D:\\clips\\test.mp4" ^
      --ckpt "D:\\NEW_FORENISC\\runs\\multi_v1\\best.pt" ^
      --out_dir "D:\\NEW_FORENISC\\explain\\test" --thr 0.5

Outputs in --out_dir:
  timeline.png        fake probability vs time with flagged segments shaded
  report.json         video score, flagged segments, per-sample probabilities
  cam_t<sec>_p<prob>.jpg   face crop | Grad-CAM overlay for the top-k frames

pip install matplotlib (plus the packages the other scripts need)

How to read it: frames are sampled every --step_sec seconds, so segment times
are only accurate to about that step. A "flagged segment" means the model's
smoothed fake probability stayed above --thr; it is the model's opinion, not
proof of manipulation. Use a threshold tuned on validation data (see
tuned_threshold in results.json from train_multi.py) rather than assuming 0.5.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from facenet_pytorch import MTCNN
from torchvision import transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import sys  # noqa: E402

_HERE = Path(__file__).resolve().parent
for _p in [_HERE, *list(_HERE.parents)[:3]]:   # script dir + up to 3 parent dirs
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
try:  # flat layout: all scripts in one folder
    from preprocess_ffpp import crop_face, detect_faces_batched  # noqa: E402
    from train_effb0 import MEAN, STD, build_model  # noqa: E402
except ImportError:  # src/ layout
    from src.preprocessing.preprocess_ffpp_mtcnn import crop_face, detect_faces_batched  # noqa: E402
    from src.training.train_effb0 import MEAN, STD, build_model  # noqa: E402


# --------------------------------------------------------------- sampling
def extract_face_samples(path, step_sec, mtcnn, size, margin, min_prob, det_batch):
    """Read the video sequentially, every step_sec seconds; return crops + times."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * step_sec)))
    times, crops, chunk, chunk_t = [], [], [], []

    def flush():
        if not chunk:
            return
        boxes = detect_faces_batched(mtcnn, chunk, min_prob, det_batch)
        for fr, t, b in zip(chunk, chunk_t, boxes):
            times.append(t)
            crops.append(None if b is None else crop_face(fr, b, margin, size))
        chunk.clear()
        chunk_t.clear()

    idx = 0
    while cap.grab():
        if idx % step == 0:
            ok, fr = cap.retrieve()
            if ok:
                chunk.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                chunk_t.append(idx / fps)
                if len(chunk) >= det_batch:
                    flush()
        idx += 1
    flush()
    cap.release()
    return np.array(times), crops, fps


# ---------------------------------------------------------------- scoring
def to_tensor(crop_rgb):
    t = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return t(crop_rgb)


@torch.no_grad()
def score_crops(model, crops, device, bs=32):
    probs = np.full(len(crops), np.nan, dtype=np.float32)
    valid = [i for i, c in enumerate(crops) if c is not None]
    for s in range(0, len(valid), bs):
        ids = valid[s:s + bs]
        x = torch.stack([to_tensor(crops[i]) for i in ids]).to(device)
        probs[ids] = torch.sigmoid(model(x).squeeze(1)).float().cpu().numpy()
    return probs


def smooth(probs, window):
    out = np.full_like(probs, np.nan)
    h = window // 2
    for i in range(len(probs)):
        seg = probs[max(0, i - h): i + h + 1]
        if not np.all(np.isnan(seg)):
            out[i] = np.nanmean(seg)
    return out


def find_segments(times, probs, thr, step_sec, min_dur):
    """Group consecutive samples with probability >= thr into time segments."""
    hits = [(t, p) for t, p in zip(times, probs) if not np.isnan(p) and p >= thr]
    groups, cur = [], []
    for t, p in hits:
        if cur and t - cur[-1][0] > 2.01 * step_sec:   # allow one missing sample
            groups.append(cur)
            cur = []
        cur.append((t, p))
    if cur:
        groups.append(cur)
    segs = []
    for g in groups:
        start, end = g[0][0], g[-1][0] + step_sec
        if end - start >= min_dur:
            peak_t, peak_p = max(g, key=lambda x: x[1])
            segs.append({"start_s": round(start, 2), "end_s": round(end, 2),
                         "mean_prob": round(float(np.mean([p for _, p in g])), 4),
                         "peak_prob": round(float(peak_p), 4),
                         "peak_time_s": round(float(peak_t), 2)})
    return segs


# --------------------------------------------------------------- Grad-CAM
def gradcam(model, crop_rgb, device):
    """Grad-CAM for the 'fake' logit on the last conv block (7x7 -> upsampled)."""
    store = {}
    hook = model.features[-1].register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    model.zero_grad()
    x = to_tensor(crop_rgb).unsqueeze(0).to(device)
    logit = model(x).squeeze()
    act = store["a"]
    grad = torch.autograd.grad(logit, act)[0]
    hook.remove()
    w = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * act).sum(1)).squeeze(0).detach().cpu().numpy()
    cam = cv2.resize(cam, (crop_rgb.shape[1], crop_rgb.shape[0]))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def overlay(crop_rgb, cam):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(crop_rgb, 0.55, heat, 0.45, 0)


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--thr", type=float, default=0.5, help="use a val-tuned threshold if you have one")
    ap.add_argument("--step_sec", type=float, default=0.25)
    ap.add_argument("--smooth", type=int, default=3, help="moving-average window (samples)")
    ap.add_argument("--min_dur", type=float, default=0.5, help="min segment length (s)")
    ap.add_argument("--top_k", type=int, default=8, help="number of Grad-CAM frames to save")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--margin", type=float, default=1.3)
    ap.add_argument("--min_prob", type=float, default=0.9)
    ap.add_argument("--det_batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    mtcnn = MTCNN(keep_all=True, device=args.device, post_process=False)
    model = build_model().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    model.eval()

    times, crops, fps = extract_face_samples(args.video, args.step_sec, mtcnn, args.size,
                                             args.margin, args.min_prob, args.det_batch)
    n_face = sum(c is not None for c in crops)
    if n_face == 0:
        raise SystemExit("No face detected in any sampled frame.")
    probs = score_crops(model, crops, device)
    sm = smooth(probs, args.smooth)
    segs = find_segments(times, sm, args.thr, args.step_sec, args.min_dur)

    valid = probs[~np.isnan(probs)]
    k = max(1, int(len(valid) * 0.3))
    video_mean = float(valid.mean())
    video_topk = float(np.sort(valid)[-k:].mean())

    # timeline plot
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(times, probs, color="lightgray", marker=".", lw=1, label="frame prob")
    ax.plot(times, sm, color="crimson", lw=2, label=f"smoothed (w={args.smooth})")
    ax.axhline(args.thr, color="black", ls="--", lw=1, label=f"threshold {args.thr}")
    for s in segs:
        ax.axvspan(s["start_s"], s["end_s"], color="red", alpha=0.15)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("P(fake)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "timeline.png", dpi=150)
    plt.close(fig)

    # Grad-CAM for the most suspicious samples
    order = [i for i in np.argsort(-np.nan_to_num(probs, nan=-1)) if crops[i] is not None][:args.top_k]
    cam_files = []
    for i in order:
        cam = gradcam(model, crops[i], device)
        panel = np.concatenate([crops[i], overlay(crops[i], cam)], axis=1)
        fname = f"cam_t{times[i]:07.2f}s_p{probs[i]:.2f}.jpg"
        cv2.imwrite(str(out / fname), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        cam_files.append(fname)

    report = {
        "video": str(args.video), "fps": fps, "step_sec": args.step_sec,
        "samples": int(len(times)), "samples_with_face": int(n_face),
        "threshold": args.thr, "video_mean_prob": video_mean,
        "video_top30pct_mean_prob": video_topk,
        "flagged_segments": segs, "cam_images": cam_files,
        "per_sample": [{"t": round(float(t), 2), "p": None if np.isnan(p) else round(float(p), 4)}
                       for t, p in zip(times, probs)],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))

    print(f"samples {len(times)} ({n_face} with a face) | mean P(fake) {video_mean:.3f} | "
          f"top-30% mean {video_topk:.3f}")
    if segs:
        for s in segs:
            print(f"  suspicious {s['start_s']:.2f}s - {s['end_s']:.2f}s "
                  f"(mean {s['mean_prob']:.2f}, peak {s['peak_prob']:.2f} at {s['peak_time_s']:.2f}s)")
    else:
        print("  no segment stayed above the threshold")
    print("Saved to", out)


if __name__ == "__main__":
    main()
