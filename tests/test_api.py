"""Integration tests for FastAPI HTML pages and JSON REST endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.config import SAMPLES_DIR
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["models_loaded"] is True
    assert data["num_classes"] == 36
    assert set(data["available_models"]) == {"efficientnet", "mobilenet"}


def test_metadata_endpoints(client: TestClient):
    classes_resp = client.get("/api/classes")
    assert classes_resp.status_code == 200
    assert classes_resp.json()["count"] == 36

    samples_resp = client.get("/api/samples")
    assert samples_resp.status_code == 200
    assert len(samples_resp.json()["samples"]) >= 5


@pytest.mark.parametrize("route", ["/", "/grad_cam", "/realtime"])
def test_ui_routes_render(client: TestClient, route: str):
    resp = client.get(route)
    assert resp.status_code == 200
    assert "ProduceVision AI" in resp.text


def test_predict_endpoint_valid_image(client: TestClient):
    img_bytes = (Path(SAMPLES_DIR) / "garlic.png").read_bytes()
    resp = client.post(
        "/api/predict?top_k=3",
        files={"file": ("garlic.png", img_bytes, "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_prediction"]["raw_label"] == "garlic"
    assert len(data["models"]["ensemble"]) == 3


def test_predict_endpoint_rejects_corrupt_file(client: TestClient):
    resp = client.post(
        "/api/predict",
        files={"file": ("bad.txt", b"hello world", "text/plain")},
    )
    assert resp.status_code == 400
    assert "Invalid or unsupported image file" in resp.json()["detail"]


def test_gradcam_endpoint_supports_both_models(client: TestClient):
    img_bytes = (Path(SAMPLES_DIR) / "onion.png").read_bytes()
    for model_name in ("efficientnet", "mobilenet"):
        resp = client.post(
            "/api/gradcam",
            files={"file": ("onion.png", img_bytes, "image/png")},
            data={"model_name": model_name, "alpha": "0.45"},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["model_used"] == model_name
        assert payload["heatmap_overlay"].startswith("data:image/jpeg;base64,")
