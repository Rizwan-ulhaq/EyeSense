"""EyeSense configuration.

The target taxonomy is the five classes from the original research. The
public dataset assembled for this build only contains genuine labels for a
subset of them (see README, Limitations); CLASSES lists the full taxonomy and
TRAINED_CLASSES is read from the dataset manifest at run time.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT.parent / "eyesense_data" / "dataset"
ARTIFACTS = PROJECT_ROOT / "artifacts"
RESULTS = PROJECT_ROOT / "results"

CLASSES = ["allergic", "bacterial", "giant_papillary", "healthy", "viral"]
CLASS_LABELS = {
    "allergic": "Allergic conjunctivitis",
    "bacterial": "Bacterial conjunctivitis",
    "giant_papillary": "Giant Papillary conjunctivitis",
    "healthy": "Healthy",
    "viral": "Viral conjunctivitis",
}

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32
FEATURE_EPOCHS = 30          # head training on frozen-backbone features
FINETUNE_EPOCHS = 4          # best backbone, last block unfrozen
LEARNING_RATE = 1e-3
FINETUNE_LR = 1e-4
