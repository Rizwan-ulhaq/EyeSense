import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyesense.evaluate import evaluate_probs


def test_perfect_predictions_score_one():
    y = np.array([0, 1, 0, 1])
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.1, 0.9]])
    m = evaluate_probs(y, probs, ["allergic", "healthy"])
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["per_class_recall"]["healthy"] == 1.0
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]


def test_metrics_keys_present():
    y = np.array([0, 1])
    probs = np.array([[0.6, 0.4], [0.4, 0.6]])
    m = evaluate_probs(y, probs, ["allergic", "healthy"])
    for k in ("accuracy", "macro_f1", "per_class_recall", "confusion_matrix", "auc"):
        assert k in m
