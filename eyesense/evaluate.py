"""Held-out test evaluation: accuracy, macro-F1, per-class recall, AUC and
the confusion matrix, computed from predicted probabilities."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)


def evaluate_probs(y_true, probs, classes):
    y_pred = probs.argmax(1)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_recall": {
            classes[i]: float(r) for i, r in enumerate(
                recall_score(y_true, y_pred, labels=range(len(classes)),
                             average=None, zero_division=0))
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=range(len(classes))).tolist(),
        "support": {classes[i]: int((y_true == i).sum()) for i in range(len(classes))},
    }
    if len(classes) == 2:
        metrics["auc"] = float(roc_auc_score(y_true, probs[:, 1]))
    else:
        try:
            metrics["auc"] = float(roc_auc_score(
                y_true, probs, multi_class="ovr", average="macro"))
        except ValueError:
            metrics["auc"] = None
    return metrics
