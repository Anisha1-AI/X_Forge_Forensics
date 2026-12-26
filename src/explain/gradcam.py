"""Grad-CAM for the visual detector (manual hooks, no extra dependency).

Target layer: backbone.late[-1] (BatchNorm after the head conv, 7x7x1280 for 224 input).
Score = fake logit. One backward pass gives one CAM per frame since frames are independent
inside the backbone.
"""
import cv2
import numpy as np
import torch


def gradcam_frames(model, frames):
    """frames: (1,T,3,224,224) normalized tensor on device.
    Returns (cams (T,224,224) in [0,1], frame_scores (T,) raw CAM mass, fake_prob)."""
    model.eval()
    acts, grads = {}, {}
    layer = model.backbone.late[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    try:
        with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):  # cuDNN RNN backward needs train mode
            logit = model(frames)
            model.zero_grad()
            logit.sum().backward()
    finally:
        h1.remove()
        h2.remove()
    a, g = acts["a"].detach(), grads["g"].detach()  # (T,C,7,7)
    w = g.mean((2, 3), keepdim=True)
    cam = torch.relu((w * a).sum(1))  # (T,7,7)
    mass = cam.flatten(1).mean(1).cpu().numpy()
    cam = cam.cpu().numpy()
    out = []
    for c in cam:
        c = cv2.resize(c, (224, 224), interpolation=cv2.INTER_CUBIC)
        c = c - c.min()
        out.append(c / (c.max() + 1e-8))
    return np.stack(out), mass, float(torch.sigmoid(logit).item())


def overlay(face_rgb, cam, alpha=0.45):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (face_rgb * (1 - alpha) + heat * alpha).astype(np.uint8)
