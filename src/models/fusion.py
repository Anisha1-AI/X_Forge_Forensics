"""Cross-modal fusion MLP.

Inputs (7 scalars, 3 modality groups) + 3 availability flags:
  visual : logit(p_visual_fake)
  audio  : logit(p_audio_spoof)
  sync   : conf, min_dist, |offset|, mean_dist, zero_dist
Outputs 3 logits: [any_fake, video_fake, audio_fake]  -> modality-level attribution.
Missing modalities are zeroed (after standardization) and flagged -> trained with modality dropout.
"""
import numpy as np
import torch
import torch.nn as nn

GROUPS = {"visual": [0], "audio": [1], "sync": [2, 3, 4, 5, 6]}
N_FEAT = 7


def logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def build_features(p_vis, p_aud, sync):
    """Return (features[7] with NaN for missing, mask[3]). Any arg may be None if unavailable.
    sync: dict(conf, min_dist, offset, mean_dist, zero_dist)."""
    f = np.full(N_FEAT, np.nan, dtype=np.float32)
    if p_vis is not None:
        f[0] = logit(p_vis)
    if p_aud is not None:
        f[1] = logit(p_aud)
    if sync is not None:
        f[2:7] = [sync["conf"], sync["min_dist"], abs(sync["offset"]), sync["mean_dist"], sync["zero_dist"]]
    mask = np.array([not np.isnan(f[g[0]]) for g in GROUPS.values()], dtype=np.float32)
    return f, mask


class FusionMLP(nn.Module):
    def __init__(self, hidden=32, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEAT + 3, hidden), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(hidden, 16), nn.ReLU(),
            nn.Linear(16, 3),
        )
        self.register_buffer("mu", torch.zeros(N_FEAT))
        self.register_buffer("sd", torch.ones(N_FEAT))
        self.register_buffer("temp", torch.ones(3))  # temperature scaling per output

    def forward(self, f, mask, calibrated=True):  # f: (B,7) raw (NaN allowed), mask: (B,3)
        x = torch.nan_to_num((f - self.mu) / self.sd, nan=0.0)
        m_feat = torch.zeros_like(x)
        for k, g in enumerate(GROUPS.values()):
            m_feat[:, g] = mask[:, [k]]
        x = x * m_feat
        out = self.net(torch.cat([x, mask], 1))
        return out / self.temp if calibrated else out
