"""Pydantic schemas for REST API requests and responses."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class PredictionItem(BaseModel):
    raw_label: str = Field(..., description="Original dataset class key")
    label: str = Field(..., description="Human-readable produce name")
    category: str = Field(..., description="Produce category (Fruit / Vegetable)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Probability score [0..1]")
    confidence_pct: str = Field(..., description="Formatted percentage string")


class PredictResponse(BaseModel):
    top_prediction: PredictionItem
    inference_ms: float = Field(..., description="Total inference latency in milliseconds")
    models: Dict[str, List[PredictionItem]]
    image_dimensions: List[int]


class GradCamResponse(BaseModel):
    model_used: str
    target_class: PredictionItem
    top_predictions: List[PredictionItem]
    original_image: str = Field(..., description="Base64 data URI of normalized input image")
    heatmap_overlay: str = Field(..., description="Base64 data URI of Grad-CAM overlay")
    inference_ms: float


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    num_classes: int
    available_models: List[str]
