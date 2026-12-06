import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from eyesense.models import BACKBONES, Classifier, FeatureExtractor


def test_nine_backbones_registered():
    assert len(BACKBONES) == 9
    assert "densenet121" in BACKBONES
    assert "convnext_tiny" in BACKBONES
    assert "vit_b_16" in BACKBONES


def test_feature_extractor_output_dim():
    ext = FeatureExtractor("mobilenet_v2").eval()
    with torch.no_grad():
        out = ext(torch.zeros(2, 3, 224, 224))
    assert out.shape == (2, ext.dim)


def test_classifier_output_shape():
    model = Classifier("mobilenet_v2", 5).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 224, 224))
    assert out.shape == (2, 5)
