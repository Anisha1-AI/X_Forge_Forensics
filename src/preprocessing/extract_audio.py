"""Cache 4-second log-mel spectrograms (80 x 400, 16 kHz, hop 160) as float16 .npy

Run:  python -m src.preprocessing.extract_audio asv|fakeavceleb [--limit N]
ASVspoof flac read directly; FakeAVCeleb audio pulled from mp4 via ffmpeg.
Short clips are tiled (repeat-padded), long clips take the first 4 s.
"""
import argparse
import hashlib
import subprocess
from multiprocessing import Pool
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "configs" / "paths.yaml"))
WORK = Path(CFG["work_dir"])
SR, SECS, N_MELS, HOP, NFFT = 16000, 4, 80, 160, 512


def key(path):
    return hashlib.md5(path.encode()).hexdigest()[:12]


def load_wave(path):
    if path.lower().endswith(".flac"):
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        return y
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-t", str(SECS), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def process(path):
    out = WORK / "mels" / f"{key(path)}.npy"
    if out.exists():
        return path, str(out), 1
    try:
        y = load_wave(path)
        if len(y) < SR // 2:
            return path, "", 0
        need = SR * SECS
        if len(y) < need:
            y = np.tile(y, int(np.ceil(need / len(y))))
        y = y[:need]
        m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=NFFT, hop_length=HOP, n_mels=N_MELS)
        m = np.log(m + 1e-6)[:, :400]
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, m.astype(np.float16))
        return path, str(out), 1
    except Exception:
        return path, "", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["asv", "fakeavceleb"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    mdir = WORK / "manifests"
    df = pd.read_csv(mdir / f"{a.name}.csv")
    if a.limit:
        df = df.head(a.limit)
    with Pool(a.workers) as p:
        res = list(tqdm(p.imap(process, df.path.tolist(), chunksize=16), total=len(df)))
    r = pd.DataFrame(res, columns=["path", "mel", "ok"])
    df = df.merge(r, on="path")
    df.to_csv(mdir / f"{a.name}_mels.csv", index=False)
    print(f"ok={df.ok.sum()}/{len(df)}")


if __name__ == "__main__":
    main()
