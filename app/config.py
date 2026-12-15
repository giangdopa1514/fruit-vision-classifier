"""Application configuration and path definitions."""

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "samples"

EFFICIENTNET_PATH = Path(
    os.getenv("EFFICIENTNET_MODEL_PATH", MODELS_DIR / "efficientnet.h5")
)
MOBILENET_PATH = Path(
    os.getenv("MOBILENET_MODEL_PATH", MODELS_DIR / "mobilenet.h5")
)

IMAGE_SIZE = (224, 224)
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", 10 * 1024 * 1024))  # 10 MB
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Weighted ensemble configuration (EfficientNetB0 has higher validation confidence)
ENSEMBLE_WEIGHTS = {
    "efficientnet": 0.60,
    "mobilenet": 0.40,
}

# Last convolutional / feature-map layers used for Grad-CAM explainability
GRADCAM_TARGET_LAYERS = {
    "efficientnet": "top_conv",
    "mobilenet": "out_relu",
}
