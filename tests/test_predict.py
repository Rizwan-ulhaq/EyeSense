import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from PIL import Image

from eyesense import config
from eyesense.data import load_manifest, split_rows

pytestmark = pytest.mark.skipif(
    not (config.ARTIFACTS / "best_model.pt").exists(),
    reason="best model artifact not trained yet")


def test_predict_on_real_test_image():
    from eyesense.predict import predict
    rows, _ = load_manifest()
    r = split_rows(rows, "test")[0]
    img = Image.open(config.DATA_ROOT / r["file"]).convert("RGB")
    out = predict(img)
    assert out["predicted_class"] in out["probabilities"]
    assert abs(sum(out["probabilities"].values()) - 1.0) < 1e-4
    assert 0.0 <= out["confidence"] <= 1.0
    assert out["taxonomy"] == config.CLASSES
