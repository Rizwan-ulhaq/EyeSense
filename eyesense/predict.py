"""Load the saved EyeSense artifact and predict on a single image."""
import json

import torch
from PIL import Image

from . import config
from .data import eval_transform
from .models import Classifier

_ARTIFACT = None


def load_artifact(artifacts_dir=config.ARTIFACTS):
    global _ARTIFACT
    if _ARTIFACT is None:
        meta = json.loads((artifacts_dir / "model_meta.json").read_text())
        model = Classifier(meta["backbone"], len(meta["classes"]))
        state = torch.load(artifacts_dir / "best_model.pt", map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        _ARTIFACT = (model, meta)
    return _ARTIFACT


@torch.no_grad()
def predict(image: Image.Image, artifacts_dir=config.ARTIFACTS):
    model, meta = load_artifact(artifacts_dir)
    x = eval_transform()(image.convert("RGB")).unsqueeze(0)
    probs = torch.softmax(model(x), dim=1)[0].numpy()
    classes = meta["classes"]
    best = int(probs.argmax())
    return {
        "predicted_class": classes[best],
        "predicted_label": config.CLASS_LABELS[classes[best]],
        "confidence": float(probs[best]),
        "probabilities": {c: float(p) for c, p in zip(classes, probs)},
        "taxonomy": config.CLASSES,
    }
