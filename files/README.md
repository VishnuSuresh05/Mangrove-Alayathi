# 🌿 Alaiyathi — Mangrove Detection Platform

> **"We save our nature."** — Center for AI, RIT

AI-powered mangrove mapping from satellite GeoTIFF imagery using a sliding-window deep learning pipeline.

---

## Project Structure

```
alaiyathi/
├── backend/
│   ├── app.py                  # FastAPI application entry point
│   ├── requirements.txt
│   ├── core/
│   │   └── inference.py        # MangroveInference — sliding window engine
│   └── utils/
│       └── preview.py          # True-colour JPEG preview generator
├── frontend/
│   └── index.html              # Single-page web interface
├── inference_results/          # Auto-created — model output GeoTIFFs & JPEGs
├── temp_uploads/               # Auto-created — transient upload buffer
└── README.md
```

---

## Setup

### 1. Install Python dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Set your model path

```bash
export MODEL_PATH="../path/to/best_model_v2.keras"
```

Or edit `MODEL_PATH` in `backend/app.py`.

### 3. Start the API server

```bash
cd backend
uvicorn app:app --host 0.0.0.0 --port 8000 --reload 
# or
python -m uvicorn app:app --reload
```

### 4. Open the frontend

Serve `frontend/index.html` with any static server, or simply open it in a browser:

```bash
# Python quick server from the project root
python -m http.server 3000
# Then open http://localhost:3000/frontend/index.html
```

---

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/api/health` | Liveness check, model status |
| POST | `/api/preview` | Return true-colour base64 JPEG (no model needed) |
| POST | `/api/predict` | Full inference → metrics + visualisation JPEG |

### POST /api/predict

**Parameters**
- `file` (form-data) — `.tif` or `.tiff` GeoTIFF
- `confidence_threshold` (query, float 0–1, default `0.5`)

**Response**
```json
{
  "status": "success",
  "metrics": {
    "total_area_ha": 12340.5,
    "mangrove_area_ha": 2107.3,
    "mangrove_percentage": 17.08,
    "average_confidence": 0.82,
    "high_confidence_pixels": 14200,
    "medium_confidence_pixels": 5300,
    "low_confidence_pixels": 2100
  },
  "visualization": "<base64-encoded JPEG>",
  "output_directory": "inference_results/scene_001"
}
```

---

## Pipeline Overview

```
GeoTIFF Upload
     │
     ▼
Band Reading & Normalisation (2%–98% percentile stretch)
     │
     ▼
NDVI / NDWI Index Computation (if model expects 9 bands)
     │
     ▼
Sliding Window Tiling (256×256 px, stride 128)
     │
     ▼
Batch Model Inference
     │
     ▼
Gaussian-weighted Stitch → Confidence Map
     │
     ▼
Binary Mask (threshold) → Metrics → GeoTIFF + JPEG Outputs
```

---

## Output Files (per scene)

| File | Description |
|------|-------------|
| `confidence_map.tif` | Float32 GeoTIFF, per-pixel probability (0–1) |
| `binary_mask.tif` | UInt8 GeoTIFF, 1 = mangrove, 0 = other |
| `mangrove_visualization.jpg` | True-colour + green detection overlay |
| `metrics.json` | Area, coverage, confidence distribution |

---

## Model Notes

- Expects `.keras` format (TensorFlow / Keras)
- Input: 256×256 patches, 7 or 9 spectral bands
- 9-band models: bands 1–7 + NDVI + NDWI (auto-computed)
- 3-band RGB inputs: pseudo-multispectral expansion applied automatically
