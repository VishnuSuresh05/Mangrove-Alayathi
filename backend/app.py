"""
Alaiyathi — FastAPI Backend
Mangrove Detection API for satellite image analysis.
"""

import os
import io
import base64
import shutil
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from core.inference import MangroveInference
from utils.preview import generate_true_color_preview

# ------------------------------------------------------------------ #
#  Configuration                                                       #
# ------------------------------------------------------------------ #

_raw_model_path = os.getenv("MODEL_PATH", "../mangrove_model_v2_20260212_105707/best_model_v2.keras")
if Path(_raw_model_path).exists():
    MODEL_PATH = _raw_model_path
elif (Path("..") / _raw_model_path).exists():
    MODEL_PATH = str(Path("..") / _raw_model_path)
else:
    MODEL_PATH = _raw_model_path

TEMP_DIR        = Path("temp_uploads")
OUTPUT_BASE_DIR = Path("inference_results")
ALLOWED_ORIGINS = ["*"]   # Tighten for production

inferencer: MangroveInference = None


# ------------------------------------------------------------------ #
#  Lifespan                                                            #
# ------------------------------------------------------------------ #

@asynccontextmanager
async def lifespan(app: FastAPI):
    global inferencer
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[Alaiyathi] Loading model from {MODEL_PATH} …")
    try:
        inferencer = MangroveInference(MODEL_PATH)
        print("[Alaiyathi] Model loaded successfully ✅")
    except Exception as exc:
        print(f"[Alaiyathi] ⚠ Model failed to load: {exc}")
        # App still starts; endpoints return 503 until model is available.

    yield

    print("[Alaiyathi] Shutting down …")


# ------------------------------------------------------------------ #
#  App                                                                 #
# ------------------------------------------------------------------ #

app = FastAPI(
    title="Alaiyathi — Mangrove Detection API",
    description="AI-powered mangrove mapping from satellite GeoTIFF imagery.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ #
#  Routes                                                              #
# ------------------------------------------------------------------ #

@app.get("/")
async def serve_frontend():
    """Serve the main frontend page."""
    frontend_path = Path(__file__).parent.parent / "frontend" / "index.html"
    if frontend_path.exists():
        return FileResponse(frontend_path)
    return HTMLResponse(content="<h1>Frontend not found.</h1>", status_code=404)

@app.get("/favicon.ico")
async def favicon():
    """Handle favicon requests gracefully."""
    frontend_path = Path(__file__).parent.parent / "frontend" / "favicon.ico"
    if frontend_path.exists():
        return FileResponse(frontend_path)
    return HTMLResponse(content="", status_code=404)

@app.get("/api/health")
async def health_check():
    """Liveness / readiness probe."""
    return {
        "status":       "ok",
        "model_loaded": inferencer is not None,
        "version":      "2.0.0",
    }


@app.post("/api/preview")
async def preview_image(file: UploadFile = File(...)):
    """
    Accept a GeoTIFF and return a true-colour JPEG preview as base64.
    Called immediately after the user picks a file — no model involved.
    """
    _validate_tif(file.filename)

    temp_path = TEMP_DIR / file.filename
    try:
        with open(temp_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)

        b64_jpg = generate_true_color_preview(str(temp_path))
        return {"preview_b64": b64_jpg}

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Preview generation failed: {exc}")
    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.post("/api/predict")
async def predict_mangrove(
    file: UploadFile = File(...),
    confidence_threshold: float = Query(default=0.5, ge=0.0, le=1.0),
):
    """
    Accept a GeoTIFF, run mangrove detection, and return metrics + visualisation.
    """
    _validate_tif(file.filename)

    if inferencer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Please check server logs.")

    scene_name = Path(file.filename).stem
    temp_path  = TEMP_DIR / file.filename
    output_dir = OUTPUT_BASE_DIR / scene_name

    try:
        with open(temp_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)

        print(f"\n[Alaiyathi] API — predicting for {file.filename} …")
        results = inferencer.predict_scene(
            str(temp_path),
            output_dir=str(output_dir),
            confidence_threshold=confidence_threshold,
        )

        # Encode visualisation image as base64 for the frontend
        viz_b64 = None
        viz_path = output_dir / "mangrove_visualization.jpg"
        if viz_path.exists():
            viz_b64 = base64.b64encode(viz_path.read_bytes()).decode()

        return {
            "status":         "success",
            "metrics":        results["metrics"],
            "metadata":       {
                k: v for k, v in results["metadata"].items()
                if k != "visualization_jpg"  # don't send file path to client
            },
            "visualization":  viz_b64,   # base64 JPEG
            "output_directory": str(output_dir),
        }

    except Exception as exc:
        print(f"[Alaiyathi] Prediction error: {exc}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")
    finally:
        if temp_path.exists():
            temp_path.unlink()


# Mount static frontend files for assets
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/frontend", StaticFiles(directory=frontend_dir), name="frontend")
elif (Path("..") / "frontend").exists():
    app.mount("/frontend", StaticFiles(directory=str(Path("..") / "frontend")), name="frontend")

# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #

def _validate_tif(filename: str):
    if not filename.lower().endswith((".tif", ".tiff")):
        raise HTTPException(status_code=400, detail="Only .tif / .tiff files are supported.")


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
