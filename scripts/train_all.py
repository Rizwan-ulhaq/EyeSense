"""Run the seven-backbone comparison, fine-tune the best, save artifacts.

Outputs (in results/ and artifacts/):
  comparison.csv / comparison.json, best_metrics.json,
  confusion_matrix.png, gradcam_<i>.png (real test images),
  artifacts/best_model.pt + model_meta.json
"""
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from eyesense import config
from eyesense.data import load_manifest, split_rows
from eyesense.evaluate import evaluate_probs
from eyesense.explain import gradcam
from eyesense.models import BACKBONES, Classifier
from eyesense.train import extract_features, finetune_best, head_predict, train_head


def main():
    torch.manual_seed(config.SEED)
    rows, classes = load_manifest()
    print("trained classes:", classes)
    results = []
    heads = {}
    feats_cache = {}
    for name in BACKBONES:
        t0 = time.time()
        feats = extract_features(name, rows, classes)
        feats_cache[name] = feats
        head, val_acc = train_head(feats, len(classes))
        heads[name] = head
        probs = head_predict(head, feats["test"][0])
        m = evaluate_probs(feats["test"][1], probs, classes)
        results.append({"model": name, "val_accuracy": round(val_acc, 4),
                        "test_accuracy": round(m["accuracy"], 4),
                        "test_macro_f1": round(m["macro_f1"], 4),
                        "test_auc": None if m["auc"] is None else round(m["auc"], 4),
                        "protocol": "frozen backbone, trained head",
                        "seconds": round(time.time() - t0, 1)})
        print(results[-1])

    best = max(results, key=lambda r: r["val_accuracy"])
    print("best by val:", best["model"])

    # Fine-tune the best backbone and compare fairly on the same test split.
    model, ft_val = finetune_best(best["model"], rows, classes,
                                  heads[best["model"]].state_dict())
    test_rows = split_rows(rows, "test")
    from eyesense.data import eval_transform, make_loader
    loader = make_loader(test_rows, classes, transform=eval_transform())
    probs_list, y_list = [], []
    with torch.no_grad():
        for x, y in loader:
            probs_list.append(torch.softmax(model(x), dim=1).numpy())
            y_list.append(y.numpy())
    ft_probs = np.concatenate(probs_list)
    y_test = np.concatenate(y_list)
    ft_metrics = evaluate_probs(y_test, ft_probs, classes)
    print("finetuned:", ft_val, ft_metrics["accuracy"], ft_metrics["macro_f1"])

    # Save whichever variant of the best backbone scores higher on val.
    if ft_val >= best["val_accuracy"]:
        variant = "fine-tuned (last block unfrozen)"
        artifact_model = model
        best_metrics = ft_metrics
        best_probs = ft_probs
    else:
        variant = "frozen backbone, trained head"
        artifact_model = Classifier(best["model"], len(classes))
        artifact_model.head.load_state_dict(heads[best["model"]].state_dict())
        artifact_model.eval()
        best_metrics = evaluate_probs(feats_cache[best["model"]]["test"][1],
                                      head_predict(heads[best["model"]],
                                                   feats_cache[best["model"]]["test"][0]),
                                      classes)
        best_probs = head_predict(heads[best["model"]],
                                  feats_cache[best["model"]]["test"][0])

    config.ARTIFACTS.mkdir(exist_ok=True)
    config.RESULTS.mkdir(exist_ok=True)
    torch.save(artifact_model.state_dict(), config.ARTIFACTS / "best_model.pt")
    meta = {"backbone": best["model"], "classes": classes, "variant": variant,
            "image_size": config.IMAGE_SIZE}
    (config.ARTIFACTS / "model_meta.json").write_text(json.dumps(meta, indent=2))

    results.append({"model": f"{best['model']} (fine-tuned)",
                    "val_accuracy": round(ft_val, 4),
                    "test_accuracy": round(ft_metrics["accuracy"], 4),
                    "test_macro_f1": round(ft_metrics["macro_f1"], 4),
                    "test_auc": None if ft_metrics["auc"] is None else round(ft_metrics["auc"], 4),
                    "protocol": "last block unfrozen, 4 epochs",
                    "seconds": None})
    with open(config.RESULTS / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    (config.RESULTS / "comparison.json").write_text(json.dumps(results, indent=2))
    (config.RESULTS / "best_metrics.json").write_text(json.dumps(
        {"backbone": best["model"], "variant": variant, **best_metrics}, indent=2))

    # Confusion matrix figure
    cm = np.array(best_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.tight_layout()
    fig.savefig(config.RESULTS / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Grad-CAM examples from real test images (first 3, one per true class order)
    shown = 0
    for r in test_rows:
        if shown >= 3:
            break
        img = Image.open(config.DATA_ROOT / r["file"]).convert("RGB")
        overlay, pred_cls, _ = gradcam(artifact_model, img)
        overlay.save(config.RESULTS / f"gradcam_{shown}.png")
        shown += 1
    print("saved artifact:", meta)
    print("best test metrics:", best_metrics)


if __name__ == "__main__":
    main()
