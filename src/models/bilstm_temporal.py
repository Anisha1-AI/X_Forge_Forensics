"""
BiLSTM Temporal Anomaly Localizer
==================================
Takes a **sequence** of per-frame EfficientNet-B0 pooled embeddings
(shape: batch × seq_len × 1280) and outputs a per-frame fake-probability
(shape: batch × seq_len), enabling fine-grained suspicious-interval detection.

Architecture
------------
  Input  (B, T, 1280)
     ↓  projection MLP   → (B, T, 256)
     ↓  BiLSTM ×2        → (B, T, 512)   [hidden=256, bidirectional]
     ↓  dropout
     ↓  Linear 512 → 1  + sigmoid
  Output (B, T)          per-frame P(fake)

Usage (inference)
-----------------
  model = BiLSTMTemporalLocalizer.load("runs/bilstm_v1/best.pt")
  probs = model.predict_sequence(embs)   # embs: np (T, 1280)  → np (T,)

Usage (training)
----------------
  logits = model(x)        # x: (B, T, 1280) → (B, T)  raw logits
  loss   = BCEWithLogitsLoss()(logits, targets)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class BiLSTMTemporalLocalizer(nn.Module):
    """
    Bidirectional LSTM that labels each frame in a temporal sequence as
    real (0) or fake (1).

    Parameters
    ----------
    in_dim   : int   Input feature dimension (1280 for EfficientNet-B0).
    proj_dim : int   Projection MLP hidden size.
    hidden   : int   BiLSTM hidden size *per direction* (total 2×hidden).
    num_layers: int  Number of stacked BiLSTM layers.
    dropout  : float Dropout applied between LSTM layers and before head.
    """

    def __init__(
        self,
        in_dim: int = 1280,
        proj_dim: int = 256,
        hidden: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.bilstm = nn.LSTM(
            input_size=proj_dim,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, 1),  # (B, T, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, T, in_dim)  — batch of embedding sequences

        Returns
        -------
        logits : (B, T)  — raw logits (apply sigmoid for probabilities)
        """
        h = self.proj(x)                          # (B, T, proj_dim)
        h, _ = self.bilstm(h)                     # (B, T, 2*hidden)
        logits = self.head(h).squeeze(-1)          # (B, T)
        return logits

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_sequence(
        self,
        embs: np.ndarray | torch.Tensor,
        device: str | torch.device = "cpu",
        chunk_size: int = 512,
    ) -> np.ndarray:
        """
        Score a **single** (possibly long) sequence of embeddings.

        Parameters
        ----------
        embs       : (T, in_dim)  numpy array or tensor
        device     : inference device
        chunk_size : process this many frames at a time (memory safety)

        Returns
        -------
        probs : (T,)  numpy float32 — per-frame P(fake)
        """
        self.eval()
        dev = torch.device(device)
        if isinstance(embs, np.ndarray):
            embs = torch.from_numpy(embs.astype(np.float32))

        T = embs.shape[0]
        all_probs: list[np.ndarray] = []

        for start in range(0, T, chunk_size):
            chunk = embs[start : start + chunk_size].unsqueeze(0).to(dev)  # (1, t, D)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                logits = self(chunk)                      # (1, t)
            probs = torch.sigmoid(logits.float()).squeeze(0).cpu().numpy()
            all_probs.append(probs)

        return np.concatenate(all_probs, axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save state_dict + constructor kwargs."""
        import json, pathlib
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "config": {
                    "in_dim":     self.proj[1].in_features,
                    "proj_dim":   self.proj[1].out_features,
                    "hidden":     self.bilstm.hidden_size,
                    "num_layers": self.bilstm.num_layers,
                },
            },
            path,
        )
        print(f"[bilstm] Saved -> {path}")

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cpu") -> "BiLSTMTemporalLocalizer":
        """Load from a checkpoint saved with .save()."""
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = ck.get("config", {})
        model = cls(**cfg)
        model.load_state_dict(ck["state_dict"])
        model.to(device)
        model.eval()
        print(f"[bilstm] Loaded <- {path}")
        return model


# ---------------------------------------------------------------------------
# Utility: derive suspicious intervals from per-frame probabilities
# ---------------------------------------------------------------------------

def bilstm_find_segments(
    times: list[float],
    probs: np.ndarray,
    threshold: float = 0.50,
    min_dur: float = 0.5,
    step_sec: float = 0.5,
) -> list[dict]:
    """
    Convert per-frame BiLSTM probabilities into suspicious time segments.

    Parameters
    ----------
    times     : list of T frame timestamps (seconds)
    probs     : (T,) numpy array of per-frame P(fake) in [0, 1]
    threshold : minimum probability to flag a frame as suspicious
    min_dur   : minimum segment length in seconds to keep
    step_sec  : expected inter-frame gap (used for end-time estimation)

    Returns
    -------
    List of dicts with keys: start_s, end_s, mean_prob, peak_prob, peak_time_s
    """
    if len(times) == 0 or len(probs) == 0:
        return []

    times_arr = np.asarray(times, dtype=np.float32)
    probs_arr = np.nan_to_num(np.asarray(probs, dtype=np.float32), nan=0.0)
    flags = probs_arr >= threshold

    segments: list[dict] = []
    in_seg = False
    seg_start = 0

    for i, f in enumerate(flags):
        if f and not in_seg:
            in_seg = True
            seg_start = i
        elif not f and in_seg:
            # close segment
            seg_probs = probs_arr[seg_start:i]
            seg_times = times_arr[seg_start:i]
            end_time = float(seg_times[-1]) + step_sec
            dur = end_time - float(seg_times[0])
            if dur >= min_dur:
                pk_idx = int(np.argmax(seg_probs))
                segments.append({
                    "start_s":    round(float(seg_times[0]), 3),
                    "end_s":      round(end_time, 3),
                    "mean_prob":  round(float(seg_probs.mean()), 4),
                    "peak_prob":  round(float(seg_probs[pk_idx]), 4),
                    "peak_time_s": round(float(seg_times[pk_idx]), 3),
                })
            in_seg = False

    # handle segment reaching the end
    if in_seg:
        seg_probs = probs_arr[seg_start:]
        seg_times = times_arr[seg_start:]
        end_time = float(seg_times[-1]) + step_sec
        dur = end_time - float(seg_times[0])
        if dur >= min_dur:
            pk_idx = int(np.argmax(seg_probs))
            segments.append({
                "start_s":    round(float(seg_times[0]), 3),
                "end_s":      round(end_time, 3),
                "mean_prob":  round(float(seg_probs.mean()), 4),
                "peak_prob":  round(float(seg_probs[pk_idx]), 4),
                "peak_time_s": round(float(seg_times[pk_idx]), 3),
            })

    return segments
