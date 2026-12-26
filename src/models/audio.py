"""Audio branch: log-mel (80x400) -> 4-block CNN -> BiGRU -> logit (1 = spoof)."""
import torch
import torch.nn as nn


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d((2, 2)))


class AudioDetector(nn.Module):
    def __init__(self, emb=128, drop=0.3):
        super().__init__()
        self.cnn = nn.Sequential(block(1, 32), block(32, 64), block(64, 96), block(96, 128))  # 80x400 -> 5x25
        self.gru = nn.GRU(128 * 5, 128, num_layers=1, batch_first=True, bidirectional=True)
        self.emb = nn.Sequential(nn.Linear(256, emb), nn.ReLU(), nn.Dropout(drop))
        self.out = nn.Linear(emb, 1)

    def forward(self, x, return_emb=False):  # x: (B,80,400) log-mel
        x = (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True) + 1e-5)
        h = self.cnn(x.unsqueeze(1))  # (B,C,5,25)
        h = h.permute(0, 3, 1, 2).flatten(2)  # (B,25,C*5)
        h, _ = self.gru(h)
        e = self.emb(h.mean(1))
        logit = self.out(e).squeeze(-1)
        return (logit, e) if return_emb else logit
