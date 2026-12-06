"""Grad-CAM for the fine-tuned Classifier (last convolutional block)."""
import numpy as np
import torch
from PIL import Image

from .data import eval_transform


def _last_conv(model):
    convs = [m for m in model.extractor.body.modules()
             if isinstance(m, torch.nn.Conv2d)]
    return convs[-1]


def gradcam(model, image: Image.Image, target_class=None):
    model.eval()
    x = eval_transform()(image.convert("RGB")).unsqueeze(0)
    activations, gradients = {}, {}

    layer = _last_conv(model)
    h1 = layer.register_forward_hook(
        lambda m, i, o: activations.update(a=o.detach()))
    h2 = layer.register_full_backward_hook(
        lambda m, gi, go: gradients.update(g=go[0].detach()))
    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0]
    cls = int(probs.argmax()) if target_class is None else target_class
    model.zero_grad()
    logits[0, cls].backward()
    h1.remove()
    h2.remove()

    a, g = activations["a"][0], gradients["g"][0]
    weights = g.mean(dim=(1, 2))
    cam = torch.relu((weights[:, None, None] * a).sum(0)).numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    heat = Image.fromarray((cam * 255).astype(np.uint8)).resize(image.size)
    heat_rgb = Image.new("RGB", image.size)
    hp = np.asarray(heat)
    heat_rgb = Image.fromarray(np.stack([
        hp, np.zeros_like(hp), (255 - hp)], axis=-1).astype(np.uint8))
    overlay = Image.blend(image.convert("RGB"), heat_rgb, 0.45)
    return overlay, int(cls), probs.detach().numpy()
