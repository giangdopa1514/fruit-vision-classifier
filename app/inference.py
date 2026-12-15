"""Model loading, image preprocessing, dual-backbone inference, and Grad-CAM explainability."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import keras
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import tensorflow as tf

from app.config import (
    EFFICIENTNET_PATH,
    ENSEMBLE_WEIGHTS,
    GRADCAM_TARGET_LAYERS,
    IMAGE_SIZE,
    MOBILENET_PATH,
)
from app.labels import CLASS_NAMES, format_class_metadata


def load_rgb_image(image_bytes: bytes) -> Tuple[Image.Image, Tuple[int, int]]:
    """Decode raw bytes into an orientation-corrected RGB PIL Image.

    Transparent PNGs/WEBPs are composited onto a white background so alpha
    channels never turn black during conversion.
    """
    if not image_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or unsupported image file.") from exc

    image = ImageOps.exif_transpose(image)
    original_size = image.size  # (width, height)

    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba).convert("RGB")
    elif image.mode != "RGB":
        image = image.convert("RGB")

    return image, original_size


def _encode_rgb_to_data_uri(rgb_array: np.ndarray, quality: int = 90) -> str:
    """Encode an RGB uint8 numpy image to a base64 JPEG data URI."""
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(
        ".jpg", bgr_array, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not ok:
        raise RuntimeError("Failed to encode visualization image.")
    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _format_top_k(probabilities: np.ndarray, top_k: int) -> List[Dict]:
    """Sort class probabilities descending and attach display metadata."""
    k = max(1, min(top_k, len(CLASS_NAMES)))
    top_indices = np.argsort(probabilities)[::-1][:k]
    results: List[Dict] = []
    for idx in top_indices:
        prob = float(probabilities[idx])
        meta = format_class_metadata(CLASS_NAMES[int(idx)])
        results.append(
            {
                **meta,
                "confidence": round(prob, 6),
                "confidence_pct": f"{prob:.2%}",
            }
        )
    return results


class ProduceClassifier:
    """Manages EfficientNetB0 + MobileNetV2 models, ensemble scoring, and Grad-CAM."""

    def __init__(
        self,
        efficientnet_path: Path = EFFICIENTNET_PATH,
        mobilenet_path: Path = MOBILENET_PATH,
    ) -> None:
        self.efficientnet_path = Path(efficientnet_path)
        self.mobilenet_path = Path(mobilenet_path)
        self.models: Dict[str, keras.Model] = {}
        self.grad_models: Dict[str, keras.Model] = {}
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and len(self.models) == 2

    def load(self) -> None:
        """Load Keras models and pre-build cached Grad-CAM subgraphs."""
        if not self.efficientnet_path.exists():
            raise FileNotFoundError(
                f"EfficientNet model not found at {self.efficientnet_path}"
            )
        if not self.mobilenet_path.exists():
            raise FileNotFoundError(
                f"MobileNet model not found at {self.mobilenet_path}"
            )

        self.models["efficientnet"] = keras.models.load_model(
            self.efficientnet_path, compile=False
        )
        self.models["mobilenet"] = keras.models.load_model(
            self.mobilenet_path, compile=False
        )

        # Pre-build Grad-CAM sub-models once to prevent TF graph retracing per request.
        for key, model in self.models.items():
            target_layer = GRADCAM_TARGET_LAYERS[key]
            self.grad_models[key] = keras.Model(
                inputs=model.inputs,
                outputs=[model.get_layer(target_layer).output, model.output],
            )

        # Warm up both models with a dummy tensor so first user request is fast.
        dummy = np.zeros((1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.float32)
        self.models["efficientnet"]([dummy], training=False)
        self.models["mobilenet"]([dummy], training=False)
        self._loaded = True

    @staticmethod
    def _prepare_inputs(image: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare model-specific input tensors from a PIL RGB image."""
        resized = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        base_array = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)

        # EfficientNetB0 includes an internal Rescaling(1/255) layer.
        eff_input = keras.applications.efficientnet.preprocess_input(base_array.copy())
        # MobileNetV2 head was trained with [0, 1] normalization.
        mob_input = base_array / 255.0
        return eff_input, mob_input

    def predict(self, image_bytes: bytes, top_k: int = 5) -> Dict:
        """Run dual-backbone classification and weighted ensemble fusion."""
        if not self.is_loaded:
            raise RuntimeError("Models are not loaded.")

        image, original_size = load_rgb_image(image_bytes)
        t0 = time.perf_counter()

        eff_input, mob_input = self._prepare_inputs(image)
        eff_probs = self.models["efficientnet"]([eff_input], training=False).numpy()[0]
        mob_probs = self.models["mobilenet"]([mob_input], training=False).numpy()[0]

        ensemble_probs = (
            ENSEMBLE_WEIGHTS["efficientnet"] * eff_probs
            + ENSEMBLE_WEIGHTS["mobilenet"] * mob_probs
        )
        # Normalize defensively in case of floating-point drift.
        total = float(np.sum(ensemble_probs))
        if total > 0:
            ensemble_probs = ensemble_probs / total

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        ensemble_top = _format_top_k(ensemble_probs, top_k)
        return {
            "top_prediction": ensemble_top[0],
            "inference_ms": elapsed_ms,
            "image_dimensions": [original_size[0], original_size[1]],
            "models": {
                "ensemble": ensemble_top,
                "efficientnet": _format_top_k(eff_probs, top_k),
                "mobilenet": _format_top_k(mob_probs, top_k),
            },
        }

    def explain_gradcam(
        self,
        image_bytes: bytes,
        model_key: str = "efficientnet",
        alpha: float = 0.45,
        class_index: Optional[int] = None,
        top_k: int = 5,
    ) -> Dict:
        """Compute Grad-CAM saliency overlay for the selected backbone."""
        if not self.is_loaded:
            raise RuntimeError("Models are not loaded.")
        if model_key not in self.grad_models:
            raise ValueError(
                f"Unsupported model '{model_key}'. Choose from: {list(self.grad_models)}"
            )

        alpha = float(np.clip(alpha, 0.1, 0.9))
        image, _ = load_rgb_image(image_bytes)
        t0 = time.perf_counter()

        eff_input, mob_input = self._prepare_inputs(image)
        model_input = eff_input if model_key == "efficientnet" else mob_input
        input_tensor = tf.convert_to_tensor(model_input, dtype=tf.float32)

        grad_model = self.grad_models[model_key]
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model([input_tensor], training=False)
            if isinstance(predictions, (list, tuple)):
                predictions = predictions[0]
            if class_index is None:
                target_idx = int(tf.argmax(predictions[0]).numpy())
            else:
                if not 0 <= class_index < len(CLASS_NAMES):
                    raise ValueError(f"class_index must be in [0, {len(CLASS_NAMES) - 1}]")
                target_idx = int(class_index)
            class_channel = predictions[:, target_idx]

        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_map = conv_outputs[0]
        heatmap = tf.squeeze(conv_map @ pooled_grads[..., tf.newaxis])
        heatmap = tf.maximum(heatmap, 0.0)
        max_val = tf.reduce_max(heatmap)
        heatmap = heatmap / tf.maximum(max_val, 1e-8)
        heatmap_np = heatmap.numpy()

        # Resize original image cleanly for side-by-side display (max 512px)
        display_img = image.copy()
        display_img.thumbnail((512, 512), Image.Resampling.LANCZOS)
        rgb_np = np.asarray(display_img, dtype=np.uint8)

        heatmap_resized = cv2.resize(
            heatmap_np, (rgb_np.shape[1], rgb_np.shape[0]), interpolation=cv2.INTER_CUBIC
        )
        heatmap_u8 = np.uint8(np.clip(255.0 * heatmap_resized, 0, 255))
        heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        overlay_rgb = cv2.addWeighted(rgb_np, 1.0 - alpha, heatmap_rgb, alpha, 0)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        probs_np = predictions[0].numpy()
        top_preds = _format_top_k(probs_np, top_k)
        target_meta = format_class_metadata(CLASS_NAMES[target_idx])
        target_prob = float(probs_np[target_idx])

        return {
            "model_used": model_key,
            "target_class": {
                **target_meta,
                "confidence": round(target_prob, 6),
                "confidence_pct": f"{target_prob:.2%}",
            },
            "top_predictions": top_preds,
            "original_image": _encode_rgb_to_data_uri(rgb_np),
            "heatmap_overlay": _encode_rgb_to_data_uri(overlay_rgb),
            "inference_ms": elapsed_ms,
        }
