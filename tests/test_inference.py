"""Unit tests for image preprocessing, ensemble scoring, and Grad-CAM."""

import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from app.config import SAMPLES_DIR
from app.inference import ProduceClassifier, load_rgb_image
from app.labels import CLASS_NAMES


@pytest.fixture(scope="module")
def classifier() -> ProduceClassifier:
    clf = ProduceClassifier()
    clf.load()
    return clf


def test_load_rgb_image_handles_rgba_and_palette():
    rgba_img = Image.new("RGBA", (64, 48), (255, 0, 0, 128))
    buf = io.BytesIO()
    rgba_img.save(buf, format="PNG")

    rgb, orig_size = load_rgb_image(buf.getvalue())
    assert rgb.mode == "RGB"
    assert orig_size == (64, 48)

    palette_img = Image.new("P", (32, 32))
    buf_p = io.BytesIO()
    palette_img.save(buf_p, format="PNG")
    rgb_p, orig_size_p = load_rgb_image(buf_p.getvalue())
    assert rgb_p.mode == "RGB"
    assert orig_size_p == (32, 32)


def test_load_rgb_image_rejects_invalid_bytes():
    with pytest.raises(ValueError):
        load_rgb_image(b"")
    with pytest.raises(ValueError):
        load_rgb_image(b"not-an-image")


def test_classifier_predicts_sample_apple(classifier: ProduceClassifier):
    sample_path = Path(SAMPLES_DIR) / "apple.png"
    result = classifier.predict(sample_path.read_bytes(), top_k=5)

    assert result["top_prediction"]["raw_label"] == "apple"
    assert result["top_prediction"]["category"] == "Fruit"
    assert result["top_prediction"]["confidence"] > 0.90
    assert result["inference_ms"] > 0
    assert set(result["models"].keys()) == {"ensemble", "efficientnet", "mobilenet"}
    assert len(result["models"]["ensemble"]) == 5


@pytest.mark.parametrize("model_name", ["efficientnet", "mobilenet"])
def test_gradcam_generates_valid_data_uris(
    classifier: ProduceClassifier, model_name: str
):
    sample_path = Path(SAMPLES_DIR) / "cauliflower.png"
    result = classifier.explain_gradcam(
        sample_path.read_bytes(),
        model_key=model_name,
        alpha=0.5,
    )

    assert result["model_used"] == model_name
    assert result["target_class"]["raw_label"] in CLASS_NAMES
    assert result["original_image"].startswith("data:image/jpeg;base64,")
    assert result["heatmap_overlay"].startswith("data:image/jpeg;base64,")
    assert len(result["top_predictions"]) == 5
