"""Dataset loading for EyeSense: manifest-driven, stratified splits already
materialised on disk by scripts/prepare_dataset.py."""
import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from . import config

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def train_transform(size=config.IMAGE_SIZE):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(size=config.IMAGE_SIZE):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_manifest(data_root: Path = config.DATA_ROOT):
    rows = list(csv.DictReader(open(data_root / "manifest.csv")))
    classes = sorted({r["class"] for r in rows})
    return rows, classes


class EyeDataset(Dataset):
    def __init__(self, rows, classes, data_root=config.DATA_ROOT, transform=None):
        self.rows = rows
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.data_root = Path(data_root)
        self.transform = transform or eval_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.data_root / r["file"]).convert("RGB")
        return self.transform(img), self.class_to_idx[r["class"]]


def split_rows(rows, split):
    return [r for r in rows if r["split"] == split]


def make_loader(rows, classes, batch_size=config.BATCH_SIZE, shuffle=False, transform=None):
    ds = EyeDataset(rows, classes, transform=transform)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                                       num_workers=2)
