"""Visual branch: frozen EfficientNet-B0 per-frame features -> BiGRU -> logit.

Frozen backbone keeps training inside 4 GB VRAM and makes head training take minutes
(features are cached once). Grad-CAM at inference runs through backbone + head.
"""
import timm
import torch
import torch.nn as nn

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def make_backbone(pretrained=True):
    return timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)  # -> 1280-d


class FTBackbone(nn.Module):
    """EfficientNet-B0 with early layers frozen (no-grad) and last blocks trainable.

    Keeps memory low enough for 4 GB: activations are only stored for blocks 5-6 + head conv.
    Grad-CAM target layer: `late[-1]`.
    """

    def __init__(self, pretrained=True, n_frozen_blocks=5):
        super().__init__()
        m = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        self.early = nn.Sequential(m.conv_stem, m.bn1, *list(m.blocks)[:n_frozen_blocks])
        self.late = nn.Sequential(*list(m.blocks)[n_frozen_blocks:], m.conv_head, m.bn2)
        for p in self.early.parameters():
            p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        self.early.eval()  # frozen BN stats
        return self

    def forward(self, x):
        with torch.no_grad():
            x = self.early(x)
        return self.late(x).mean((2, 3))  # (N,1280)


class BiGRUHead(nn.Module):
    def __init__(self, in_dim=1280, hidden=256, emb=128, drop=0.4):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(in_dim, 512), nn.ReLU())
        self.gru = nn.GRU(512, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.emb = nn.Sequential(nn.Linear(hidden * 2, emb), nn.ReLU(), nn.Dropout(drop))
        self.out = nn.Linear(emb, 1)

    def forward(self, x, return_emb=False):  # x: (B,T,1280)
        h, _ = self.gru(self.proj(x))
        e = self.emb(h.mean(1))
        logit = self.out(e).squeeze(-1)
        return (logit, e) if return_emb else logit


class BiGRUAttnHead(nn.Module):
    """BiGRU with learned attention + max pooling, so a few strongly fake frames are not diluted."""

    def __init__(self, in_dim=1280, hidden=256, emb=128, drop=0.4):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(in_dim, 512), nn.ReLU())
        self.gru = nn.GRU(512, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.att = nn.Linear(hidden * 2, 1)
        self.emb = nn.Sequential(nn.Linear(hidden * 4, emb), nn.ReLU(), nn.Dropout(drop))
        self.out = nn.Linear(emb, 1)

    def forward(self, x, return_emb=False):  # x: (B,T,1280)
        h, _ = self.gru(self.proj(x))
        w = torch.softmax(self.att(h), 1)
        pooled = torch.cat([(w * h).sum(1), h.max(1).values], 1)
        e = self.emb(pooled)
        logit = self.out(e).squeeze(-1)
        return (logit, e) if return_emb else logit


class VisualDetector(nn.Module):
    """Full model for inference/Grad-CAM: frames (B,T,3,224,224) normalized -> logit."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, frames, return_emb=False):
        b, t = frames.shape[:2]
        f = self.backbone(frames.flatten(0, 1)).view(b, t, -1)
        return self.head(f, return_emb)
