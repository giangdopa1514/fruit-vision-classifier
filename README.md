# ProduceVision AI — Fruit & Vegetable Classifier

A production-ready computer vision web application that classifies **36 fruit and vegetable classes** using a **dual-backbone deep learning ensemble** (**EfficientNetB0** + **MobileNetV2**) paired with **interactive Grad-CAM visual explainability** and **real-time browser webcam inference**.

## Key Features

- **Dual-Backbone Ensemble Inference**: Runs both **EfficientNetB0** and **MobileNetV2** in parallel and fuses predictions via a weighted ensemble (`60%` EfficientNetB0 / `40%` MobileNetV2), reporting per-model confidence scores and inference latency.
- **Interactive Grad-CAM Explainability (XAI)**: Visualizes spatial activation heatmaps for **both** backbones (`top_conv` in EfficientNetB0 and `out_relu` in MobileNetV2) with adjustable overlay opacity and per-class target inspection.
- **Browser-Native Live Webcam**: Uses `MediaDevices.getUserMedia` to stream frames from the client camera directly to `/api/predict` with automatic hardware cleanup when paused or switching tabs.
- **Robust Image Pipeline**: Handles EXIF auto-orientation, composites transparent PNG/WEBP alpha channels cleanly onto white backgrounds, enforces upload size guards, and renders in-memory base64 overlays with zero disk clutter.
- **RESTful API & OpenAPI Docs**: Typed FastAPI endpoints (`/api/predict`, `/api/gradcam`, `/api/classes`, `/api/health`) documented automatically at `/docs`.

## Architecture

```mermaid
flowchart LR
    A["Client UI / Webcam / API"] --> B["FastAPI (Async + Threadpool)"]
    B --> C["PIL Preprocessing (EXIF + Alpha Composite)"]
    C --> D["EfficientNetB0 (224x224)"]
    C --> E["MobileNetV2 (224x224)"]
    D --> F["Weighted Ensemble (0.6 / 0.4)"]
    E --> F
    D --> G["Cached Grad-CAM Subgraph"]
    E --> G
    F --> H["JSON / Interactive Dashboard"]
    G --> H
```

## Project Structure

```text
fruit-vision-classifier/
├── app/
│   ├── config.py        # Paths, ensemble weights, Grad-CAM target layers, limits
│   ├── inference.py     # ProduceClassifier service, preprocessing, Grad-CAM engine
│   ├── labels.py        # 36 produce classes & Fruit/Vegetable category taxonomy
│   ├── main.py          # FastAPI lifespan, HTML dashboard & REST API routes
│   └── schemas.py       # Pydantic response schemas for OpenAPI
├── models/
│   ├── efficientnet.h5  # Fine-tuned EfficientNetB0 (36 classes)
│   └── mobilenet.h5     # Fine-tuned MobileNetV2 (36 classes)
├── static/
│   ├── css/styles.css   # Responsive dark-mode UI styling
│   ├── js/app.js        # Drag-and-drop, sample gallery, Grad-CAM & WebRTC webcam
│   └── samples/         # Curated sample images for instant 1-click testing
├── templates/
│   └── index.html       # Multi-tab interactive web dashboard
├── tests/
│   ├── test_api.py      # FastAPI integration tests
│   └── test_inference.py# Preprocessing, ensemble & Grad-CAM unit tests
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Quickstart

### 1. Clone & Set Up Virtual Environment

```powershell
git clone https://github.com/<giangdopa1514>/fruit-vision-classifier.git
cd fruit-vision-classifier

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> On Linux/macOS: `source .venv/bin/activate`

### 2. Run the Application

```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open in your browser:
- **Web Dashboard**: `http://127.0.0.1:8000/`
- **Interactive API Docs (Swagger UI)**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/api/health`

### 3. Run with Docker

```bash
docker build -t produce-vision-ai .
docker run -p 8000:8000 produce-vision-ai
```

## API Usage Example

```bash
curl -X POST "http://127.0.0.1:8000/api/predict?top_k=3" \
  -F "file=@static/samples/apple.png"
```

## Running Tests

```powershell
pip install -r requirements-dev.txt
pytest -v
```

## Tech Stack

- **Backend**: FastAPI, Uvicorn, Pydantic, Jinja2
- **Deep Learning & Vision**: TensorFlow 2.19, Keras 3, EfficientNetB0, MobileNetV2, OpenCV, Pillow, NumPy
- **Frontend**: Vanilla JavaScript (ES6+), HTML5 Canvas / WebRTC `getUserMedia`, Responsive CSS
- **Testing & Packaging**: Pytest, HTTPX, Docker

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
