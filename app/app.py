"""EyeSense web app.

Views: Overview (measured results), Test (upload or camera capture),
Results (seven-model comparison, confusion matrix, Grad-CAM examples),
About (taxonomy and method). The /predict endpoint returns the predicted
class, confidence, per-class probabilities and a Grad-CAM overlay.
"""
import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask, jsonify, render_template, request
from PIL import Image

from eyesense import config
from eyesense.explain import gradcam
from eyesense.predict import load_artifact, predict

app = Flask(__name__)


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def results_payload():
    comparison = _read_json(config.RESULTS / "comparison.json") or []
    best = _read_json(config.RESULTS / "best_metrics.json")
    summary = _read_json(config.DATA_ROOT / "dataset_summary.json")
    counts = {}
    if summary:
        for cls, info in summary.get("classes", {}).items():
            counts[cls] = {"train": info["train"], "val": info["val"],
                           "test": info["test"], "total": info["kept_unique"]}
    return {"comparison": comparison, "best": best, "class_counts": counts,
            "taxonomy": config.CLASSES,
            "class_labels": config.CLASS_LABELS}


def _to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.route("/")
def overview():
    return render_template("overview.html", active="overview")


@app.route("/test")
def test_page():
    return render_template("test.html", active="test")


@app.route("/results")
def results_page():
    return render_template("results.html", active="results",
                           payload=results_payload())


@app.route("/about")
def about_page():
    return render_template("about.html", active="about",
                           labels=config.CLASS_LABELS)


@app.route("/figures/<name>")
def figure(name):
    from flask import abort, send_from_directory
    if name not in ("confusion_matrix.png", "gradcam_0.png", "gradcam_1.png",
                    "gradcam_2.png"):
        abort(404)
    return send_from_directory(config.RESULTS, name)


@app.route("/api/results")
def api_results():
    return jsonify(results_payload())


@app.route("/predict", methods=["POST"])
def predict_route():
    if "image" not in request.files or request.files["image"].filename == "":
        return jsonify({"error": "No image uploaded."}), 400
    try:
        image = Image.open(request.files["image"].stream).convert("RGB")
    except Exception:
        return jsonify({"error": "That file could not be read as an image."}), 400
    result = predict(image)
    model, _ = load_artifact()
    overlay, _, _ = gradcam(model, image)
    result["gradcam"] = _to_data_uri(overlay)
    result["original"] = _to_data_uri(image)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
