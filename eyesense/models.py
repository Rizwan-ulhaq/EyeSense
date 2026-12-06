"""Nine transfer-learning backbones compared in EyeSense.

The seven classic architectures: Xception is not available in torchvision,
so ResNet-101 takes the seventh classic slot. Two modern challengers run
under the identical protocol: ConvNeXt-Tiny and ViT-B/16 (the ViT variant
whose ImageNet weights are available in torchvision).
Each factory returns (model_with_identity_head, feature_dim). The model is
used in two modes: frozen feature extractor, or fine-tunable classifier once
a head from eyesense.heads is attached.
"""
import torch.nn as nn
from torchvision import models


def _densenet121():
    m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    return m.features, m.classifier.in_features


def _resnet50():
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    return nn.Sequential(*list(m.children())[:-1]), m.fc.in_features


def _vgg16():
    m = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    # FeatureExtractor applies global average pooling, so the feature size is
    # the channel count of the last conv block (512), not the flattened
    # 25088 used by VGG's own classifier.
    return m.features, 512


def _mobilenet_v2():
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
    return m.features, m.classifier[1].in_features


def _efficientnet_b0():
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    return m.features, m.classifier[1].in_features


def _inception_v3():
    # The IMAGENET1K_V1 weights require aux_logits=True at construction.
    # Replacing fc with identity makes forward() return the 2048-dim
    # pooled features (in eval mode; in train mode the extractor takes
    # element 0 of the returned InceptionOutputs).
    m = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1)
    dim = m.fc.in_features
    m.fc = nn.Identity()
    return m, dim


def _resnet101():
    m = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V2)
    return nn.Sequential(*list(m.children())[:-1]), m.fc.in_features


def _convnext_tiny():
    m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    return m.features, m.classifier[-1].in_features


def _vit_b_16():
    m = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    # Replace the classification head with identity: forward() then returns
    # the encoder's class-token representation (hidden_dim = 768).
    m.heads = nn.Identity()
    return m, m.hidden_dim


BACKBONES = {
    "densenet121": _densenet121,
    "resnet50": _resnet50,
    "vgg16": _vgg16,
    "mobilenet_v2": _mobilenet_v2,
    "efficientnet_b0": _efficientnet_b0,
    "inception_v3": _inception_v3,
    "resnet101": _resnet101,
    "convnext_tiny": _convnext_tiny,
    "vit_b_16": _vit_b_16,
}

# The two modern challengers, trained separately by
# scripts/train_challengers.py under the identical protocol.
CHALLENGERS = ("convnext_tiny", "vit_b_16")


class FeatureExtractor(nn.Module):
    """Backbone + global average pooling, output a flat feature vector."""

    def __init__(self, name: str):
        super().__init__()
        body, dim = BACKBONES[name]()
        self.body = body
        self.dim = dim
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        f = self.body(x)
        if isinstance(f, tuple):          # DenseNet features return tensor; guard anyway
            f = f[0]
        if f.ndim == 4:
            f = self.pool(f).flatten(1)
        return f


class Classifier(nn.Module):
    def __init__(self, name: str, num_classes: int):
        super().__init__()
        self.extractor = FeatureExtractor(name)
        d = self.extractor.dim
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, num_classes))

    def forward(self, x):
        return self.head(self.extractor(x))
