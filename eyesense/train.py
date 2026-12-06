"""Training protocol (identical for every backbone):

1. Feature extraction — ImageNet-pretrained backbone, frozen. Features are
   extracted once per split.
2. Head training — dropout + linear head trained on the frozen features
   (Adam, cross-entropy, FEATURE_EPOCHS epochs, best val accuracy kept).
3. The best backbone overall is then fine-tuned end to end with its last
   block unfrozen for FINETUNE_EPOCHS epochs and re-evaluated; the better of
   its two variants (feature-head vs fine-tuned) is saved as the artifact.
"""
import numpy as np
import torch
import torch.nn as nn

from . import config
from .data import eval_transform, make_loader, split_rows, train_transform
from .models import Classifier, FeatureExtractor

DEVICE = torch.device("cpu")


@torch.no_grad()
def extract_features(name, rows, classes):
    ext = FeatureExtractor(name).eval()
    out = {}
    for split in ("train", "val", "test"):
        loader = make_loader(split_rows(rows, split), classes, transform=eval_transform())
        feats, labels = [], []
        for x, y in loader:
            feats.append(ext(x).numpy())
            labels.append(y.numpy())
        out[split] = (np.concatenate(feats), np.concatenate(labels))
    return out


def train_head(features, num_classes, seed=config.SEED):
    torch.manual_seed(seed)
    (xtr, ytr), (xva, yva) = features["train"], features["val"]
    dim = xtr.shape[1]
    head = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, num_classes))
    opt = torch.optim.Adam(head.parameters(), lr=config.LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    xtr_t, ytr_t = torch.tensor(xtr), torch.tensor(ytr)
    xva_t, yva_t = torch.tensor(xva), torch.tensor(yva)
    best_state, best_acc = None, -1.0
    for _ in range(config.FEATURE_EPOCHS):
        head.train()
        perm = torch.randperm(len(xtr_t))
        for i in range(0, len(perm), config.BATCH_SIZE):
            idx = perm[i:i + config.BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(head(xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            acc = (head(xva_t).argmax(1) == yva_t).float().mean().item()
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, best_acc


@torch.no_grad()
def head_predict(head, feats):
    logits = head(torch.tensor(feats))
    return torch.softmax(logits, dim=1).numpy()


def finetune_best(name, rows, classes, head_state):
    """Unfreeze the last block of the best backbone and train briefly."""
    torch.manual_seed(config.SEED)
    model = Classifier(name, len(classes))
    # transplant the trained head
    model.head.load_state_dict(head_state)
    for p in model.extractor.body.parameters():
        p.requires_grad = False
    children = list(model.extractor.body.children())
    for p in children[-1].parameters():
        p.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=config.FINETUNE_LR)
    loss_fn = nn.CrossEntropyLoss()
    tr = make_loader(split_rows(rows, "train"), classes, shuffle=True,
                     transform=train_transform())
    va = make_loader(split_rows(rows, "val"), classes, transform=eval_transform())
    best_state, best_acc = None, -1.0
    for _ in range(config.FINETUNE_EPOCHS):
        model.train()
        for x, y in tr:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in va:
                correct += (model(x).argmax(1) == y).sum().item()
                total += len(y)
        acc = correct / total
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_acc
