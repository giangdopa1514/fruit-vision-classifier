"""FastAPI web application and REST API for dual-backbone fruit & vegetable classification."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import MAX_UPLOAD_BYTES, SAMPLES_DIR, STATIC_DIR, TEMPLATES_DIR
from app.inference import ProduceClassifier
from app.labels import CLASS_NAMES, format_class_metadata
from app.schemas import GradCamResponse, HealthResponse, PredictResponse

classifier = ProduceClassifier()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load and warm up deep learning models once at startup."""
    classifier.load()
    yield


app = FastAPI(
    title="ProduceVision AI — Fruit & Vegetable Classifier",
    description=(
        "Dual-backbone deep learning classifier (EfficientNetB0 + MobileNetV2 ensemble) "
        "covering 36 fruit & vegetable classes with interactive Grad-CAM explainability."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _list_sample_images() -> List[Dict[str, str]]:
    """Return sorted list of curated demo sample images under static/samples."""
    if not SAMPLES_DIR.exists():
        return []
    items = []
    for path in sorted(SAMPLES_DIR.iterdir()):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            items.append(
                {
                    "filename": path.name,
                    "label": path.stem.replace("_", " ").title(),
                    "url": f"/static/samples/{path.name}",
                }
            )
    return items


async def _read_validated_upload(file: UploadFile) -> bytes:
    """Read uploaded bytes while enforcing size limits."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        max_mb = MAX_UPLOAD_BYTES / (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds maximum allowed size of {max_mb:.0f} MB.",
        )
    return data


def _render_dashboard(request: Request, active_tab: str = "classify") -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "active_tab": active_tab,
            "samples": _list_sample_images(),
            "classes": [format_class_metadata(c) for c in CLASS_NAMES],
            "num_classes": len(CLASS_NAMES),
        },
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def home_page(request: Request):
    return _render_dashboard(request, active_tab="classify")


@app.get("/grad_cam", response_class=HTMLResponse, include_in_schema=False)
async def gradcam_page(request: Request):
    return _render_dashboard(request, active_tab="gradcam")


@app.get("/realtime", response_class=HTMLResponse, include_in_schema=False)
async def realtime_page(request: Request):
    return _render_dashboard(request, active_tab="webcam")


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Verify service readiness and loaded models."""
    return HealthResponse(
        status="ok" if classifier.is_loaded else "initializing",
        models_loaded=classifier.is_loaded,
        num_classes=len(CLASS_NAMES),
        available_models=list(classifier.models.keys()),
    )


@app.get("/api/classes", tags=["Metadata"])
async def list_classes():
    """Return all 36 supported produce classes and their categories."""
    return {
        "count": len(CLASS_NAMES),
        "classes": [format_class_metadata(c) for c in CLASS_NAMES],
    }


@app.get("/api/samples", tags=["Metadata"])
async def list_samples():
    """Return curated sample images available for quick demo testing."""
    return {"samples": _list_sample_images()}


@app.post("/api/predict", response_model=PredictResponse, tags=["Inference"])
async def predict_image(
    file: UploadFile = File(..., description="Image file (PNG, JPG, WEBP, BMP)"),
    top_k: int = Query(5, ge=1, le=36, description="Number of top classes to return"),
):
    """Classify an uploaded produce image using EfficientNetB0, MobileNetV2, and Ensemble."""
    image_bytes = await _read_validated_upload(file)
    try:
        result = await run_in_threadpool(classifier.predict, image_bytes, top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result


@app.post("/api/gradcam", response_model=GradCamResponse, tags=["Explainability"])
async def gradcam_explain(
    file: UploadFile = File(..., description="Image file to explain"),
    model_name: str = Form("efficientnet", description="Backbone: efficientnet or mobilenet"),
    alpha: float = Form(0.45, description="Heatmap overlay opacity (0.1 to 0.9)"),
    class_index: Optional[int] = Form(
        None, description="Optional target class index [0..35]; defaults to top prediction"
    ),
):
    """Generate a Grad-CAM saliency heatmap overlay for the uploaded image."""
    image_bytes = await _read_validated_upload(file)
    try:
        result = await run_in_threadpool(
            classifier.explain_gradcam,
            image_bytes,
            model_name,
            alpha,
            class_index,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result
