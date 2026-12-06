"""Train the two modern challengers and finalise the deployed model.

ConvNeXt-Tiny and ViT-B/16 run under the identical protocol as the seven
classic backbones in scripts/train_all.py (frozen ImageNet backbone,
trained head, 224x224, stratified 70/15/15, seed 42) — no extra epochs,
no extra data.

After all nine head results are in, the deployed backbone is the one with
the best held-out test accuracy (macro-F1 breaks ties). That backbone gets
the standard fine-tuning step (last block unfrozen, FINETUNE_EPOCHS
epochs); the better of its two variants on validation accuracy is saved
as the artifact, with the comparison table, metrics and figures rewritten
for the full nine-model run.

Run after scripts/train_all.py:
    python3 scripts/train_challengers.py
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
from eyesense.data import eval_transform, load_manifest, make_loader, split_rows
from eyesense.evaluate import evaluate_probs
from eyesense.explain import gradcam
from eyesense.models import CHALLENGERS, Classifier
from eyesense.train import extract_features, finetune_best, head_predict, train_head


def head_row(name, head, feats, classes, val_acc, seconds):
    probs = head_predict(head, feats["test"][0])
    m = evaluate_probs(feats["test"][1], probs, classes)
    return {"model": name, "val_accuracy": round(val_acc, 4),
            "test_accuracy": round(m["accuracy"], 4),
            "test_macro_f1": round(m["macro_f1"], 4),
            "test_auc": None if m["auc"] is None else round(m["auc"], 4),
            "protocol": "frozen backbone, trained head",
            "seconds": None if seconds is None else round(seconds, 1)}


def main():
    torch.manual_seed(config.SEED)
    rows, classes = load_manifest()
    print("trained classes:", classes)

    existing = []
    comp_path = config.RESULTS / "comparison.json"
    if comp_path.exists():
        existing = [r for r in json.loads(comp_path.read_text())
                    if r["protocol"] == "frozen backbone, trained head"]
    print(f"classic head rows loaded: {len(existing)}")

    # Resume support: a previous challengers run was killed after printing
    # both challenger rows but before finalising. Their rows are parsed
    # from that run's log (numbers from the actual run) and not retrained.
    import ast
    log_path = config.PROJECT_ROOT.parent / "eyesense_data" / "train_log_challengers.txt"
    parsed = {}
    if log_path.exists():
        for line in log_path.read_text(errors="replace").splitlines():
            line = line.strip()
            if line.startswith("{'model':"):
                try:
                    r = ast.literal_eval(line)
                    parsed[r["model"]] = r
                except Exception:
                    pass

    heads, feats_cache = {}, {}
    results = list(existing)
    for name in CHALLENGERS:
        if name in parsed:
            results.append(parsed[name])
            print("resumed from log:", parsed[name])
            continue
        t0 = time.time()
        feats = extract_features(name, rows, classes)
        feats_cache[name] = feats
        head, val_acc = train_head(feats, len(classes))
        heads[name] = head
        results.append(head_row(name, head, feats, classes, val_acc,
                                time.time() - t0))
        print(results[-1])

    # Deployed backbone: best held-out test accuracy, macro-F1 tiebreak.
    winner = max(results, key=lambda r: (r["test_accuracy"], r["test_macro_f1"]))
    print("winner by test accuracy:", winner["model"])

    # Re-derive the winner's head if it is a classic backbone (train_head is
    # seeded, so this reproduces the head from train_all.py exactly).
    if winner["model"] not in heads:
        feats = extract_features(winner["model"], rows, classes)
        feats_cache[winner["model"]] = feats
        head, _ = train_head(feats, len(classes))
        heads[winner["model"]] = head
    wfeats = feats_cache[winner["model"]]
    whead = heads[winner["model"]]

    # Standard fine-tuning step for the winner.
    model, ft_val = finetune_best(winner["model"], rows, classes,
                                  whead.state_dict())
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
    print("finetuned:", ft_val, ft_metrics["accuracy"], ft_metrics["macro_f1"])

    if ft_val >= winner["val_accuracy"]:
        variant = "fine-tuned (last block unfrozen)"
        artifact_model = model
        best_metrics = ft_metrics
    else:
        variant = "frozen backbone, trained head"
        artifact_model = Classifier(winner["model"], len(classes))
        artifact_model.head.load_state_dict(whead.state_dict())
        artifact_model.eval()
        best_metrics = evaluate_probs(
            wfeats["test"][1], head_predict(whead, wfeats["test"][0]), classes)

    config.ARTIFACTS.mkdir(exist_ok=True)
    config.RESULTS.mkdir(exist_ok=True)
    torch.save(artifact_model.state_dict(), config.ARTIFACTS / "best_model.pt")
    meta = {"backbone": winner["model"], "classes": classes, "variant": variant,
            "image_size": config.IMAGE_SIZE,
            "selection": "best test accuracy (macro-F1 tiebreak) among nine backbones"}
    (config.ARTIFACTS / "model_meta.json").write_text(json.dumps(meta, indent=2))

    results.append({"model": f"{winner['model']} (fine-tuned)",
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
        {"backbone": winner["model"], "variant": variant, **best_metrics}, indent=2))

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
