#!/usr/bin/env python3
"""
Train EfficientNet-B0 (ImageNet-pretrained) for real/fake face classification
on the crops produced by preprocess_ffpp.py.

Expects manifest.csv with columns: path, split, label, method, video
(path relative to --data_dir; label in {"real","fake"}; split in {train,val,test}).

pip install torch torchvision pandas scikit-learn pillow tqdm

Example:
  python train_effb0.py --data_dir "D:\\NEW_FORENISC\\data_cache\\ffpp_faces_jpg" \
      --out_dir "D:\\NEW_FORENISC\\runs\\effb0_v1" --epochs 10 --batch_size 32
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class FaceDataset(Dataset):
    def __init__(self, df, root, tfm):
        self.df, self.root, self.tfm = df.reset_index(drop=True), Path(root), tfm
        self.y = (self.df["label"] == "fake").astype(np.float32).values  # real=0, fake=1

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(self.root / self.df.at[i, "path"]).convert("RGB")
        return self.tfm(img), torch.tensor(self.y[i])


def make_tfms(size):
    train = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.15, 0.15, 0.1, 0.02),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    evalt = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train, evalt


def build_model():
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
    return m


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = []
    for x, _ in tqdm(loader, desc="eval", leave=False):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True)).squeeze(1)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(probs)


def report(df, probs, name):
    y = (df["label"] == "fake").astype(int).values
    pred = (probs >= 0.5).astype(int)
    res = {"split": name,
           "frame_acc": float((pred == y).mean()),
           "frame_auc": float(roc_auc_score(y, probs))}
    # video-level: average frame probabilities per video
    v = df.assign(p=probs, y=y).groupby("video").agg(p=("p", "mean"), y=("y", "first"))
    res["video_acc"] = float(((v.p >= 0.5).astype(int) == v.y).mean())
    res["video_auc"] = float(roc_auc_score(v.y, v.p))
    # per-method accuracy (frame level)
    res["per_method_acc"] = {
        m: float((pred[g.index] == y[g.index]).mean())
        for m, g in df.reset_index(drop=True).groupby("method")
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=3, help="early stop on val AUC")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(Path(args.data_dir) / "manifest.csv")
    parts = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    # safety check: no video may appear in more than one split
    seen = {s: set(p.video) for s, p in parts.items()}
    assert not (seen["train"] & seen["val"] or seen["train"] & seen["test"]
                or seen["val"] & seen["test"]), "video overlap between splits!"
    print({s: len(p) for s, p in parts.items()}, "device:", device)

    t_train, t_eval = make_tfms(args.size)
    mk = lambda s, t, shuf: DataLoader(
        FaceDataset(parts[s], args.data_dir, t), batch_size=args.batch_size,
        shuffle=shuf, num_workers=args.workers, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0, drop_last=shuf)
    dl_train, dl_val, dl_test = mk("train", t_train, True), mk("val", t_eval, False), mk("test", t_eval, False)

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(dl_train), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    crit = nn.BCEWithLogitsLoss()

    best_auc, bad, history = -1.0, 0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for x, y in tqdm(dl_train, desc=f"epoch {ep}/{args.epochs}"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = crit(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        val = report(parts["val"], predict(model, dl_val, device), "val")
        val["epoch"], val["train_loss"] = ep, run / len(dl_train)
        history.append(val)
        print(f"ep{ep} loss {val['train_loss']:.4f} | val frame acc {val['frame_acc']:.4f} "
              f"auc {val['frame_auc']:.4f} | video acc {val['video_acc']:.4f} auc {val['video_auc']:.4f}")
        if val["frame_auc"] > best_auc:
            best_auc, bad = val["frame_auc"], 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("Early stopping.")
                break

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    test = report(parts["test"], predict(model, dl_test, device), "test")
    print(json.dumps(test, indent=2))
    (out / "results.json").write_text(json.dumps({"history": history, "test": test}, indent=2))


if __name__ == "__main__":  # required on Windows for DataLoader workers
    main()
