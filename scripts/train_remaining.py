"""Resume the classic comparison after the inception_v3 crash.

The first train_all.py run completed five of the seven classic backbones
(densenet121, resnet50, vgg16, mobilenet_v2, efficientnet_b0) and then
crashed constructing inception_v3 (the IMAGENET1K_V1 weights require
aux_logits=True; fixed in eyesense/models.py). Their result rows exist
only in the run log, so this script:

  1. parses those five head rows out of the training log (ast.literal_eval
     on the printed dict lines — the numbers come from the actual run),
  2. trains the two remaining backbones (inception_v3, resnet101) under
     the identical protocol,
  3. performs the same finalisation as train_all.py: best backbone by
     validation accuracy is fine-tuned (last block unfrozen), the better
     variant on validation is saved as the artifact, and comparison /
     metrics / figures are written.

scripts/train_challengers.py then extends the table to nine models and
re-selects the deployed model by test accuracy, as approved.
"""
import ast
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
from eyesense.data import eval_transform, load_manifest, make_loader, split_rows
from eyesense.evaluate import evaluate_probs
from eyesense.explain import gradcam
from eyesense.models import Classifier
from eyesense.train import extract_features, finetune_best, head_predict, train_head

LOG = config.PROJECT_ROOT.parent / "eyesense_data" / "train_log_4class.txt"
REMAINING = ("inception_v3", "resnet101")


def parse_log_rows():
    rows = []
    for line in LOG.read_text(errors="replace").splitlines():
        line = line.strip()
        if line.startswith("{'model':"):
            try:
                rows.append(ast.literal_eval(line))
            except Exception:
                pass
    return rows


def main():
    torch.manual_seed(config.SEED)
    rows, classes = load_manifest()
    print("trained classes:", classes)
    results = parse_log_rows()
    print(f"parsed {len(results)} completed rows from log")
    done = {r["model"] for r in results}

    heads, feats_cache = {}, {}
    for name in REMAINING:
        if name in done:
            continue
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
        print(results[-1], flush=True)

    best = max(results, key=lambda r: r["val_accuracy"])
    print("best by val:", best["model"], flush=True)

    # The best backbone's head was not persisted by the crashed run;
    # train_head is seeded, so re-deriving it reproduces it exactly.
    if best["model"] not in heads:
        feats = extract_features(best["model"], rows, classes)
        feats_cache[best["model"]] = feats
        head, _ = train_head(feats, len(classes))
        heads[best["model"]] = head

    model, ft_val = finetune_best(best["model"], rows, classes,
                                  heads[best["model"]].state_dict())
    test_rows = split_rows(rows, "test")
    loader = make_loader(test_rows, classes, transform=eval_transform())
    probs_list, y_list = [], []
    with torch.no_grad():
        for x, y in loader:
            probs_list.append(torch.softmax(model(x), dim=1).numpy())
            y_list.append(y.numpy())
    ft_probs = np.concatenate(probs_list)
    y_test = np.concatenate(y_list)
    ft_metrics = evaluate_probs(y_test, ft_probs, classes)
    print("finetuned:", ft_val, ft_metrics["accuracy"], ft_metrics["macro_f1"], flush=True)

    if ft_val >= best["val_accuracy"]:
        variant = "fine-tuned (last block unfrozen)"
        artifact_model = model
        best_metrics = ft_metrics
    else:
        variant = "frozen backbone, trained head"
        artifact_model = Classifier(best["model"], len(classes))
        artifact_model.head.load_state_dict(heads[best["model"]].state_dict())
        artifact_model.eval()
        best_metrics = evaluate_probs(
            feats_cache[best["model"]]["test"][1],
            head_predict(heads[best["model"]],
                         feats_cache[best["model"]]["test"][0]), classes)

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
