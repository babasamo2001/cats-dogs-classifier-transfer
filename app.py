import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from mangum import Mangum
from PIL import Image

from inference import predict_image
from src.utils import setup_logger

BASE_DIR = Path(__file__).resolve().parent
LOCAL_MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "models" / "best_model_savedmodel"))
LOG_DIR = Path(os.getenv("LOG_DIR", "/tmp" if os.path.isdir("/tmp") and os.name != "nt" else BASE_DIR / "logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

request_count = 0

logger = setup_logger("app", str(LOG_DIR / "app.log"))
infer_logger = setup_logger("inference", str(LOG_DIR / "inference.log"))

model: Any = None
model_load_error: str | None = None


def resolve_saved_model_dir() -> Path:
    """Support either models/best_model_savedmodel/ or saved_model.pb directly inside models/."""
    if (LOCAL_MODEL_DIR / "saved_model.pb").exists():
        return LOCAL_MODEL_DIR
    fallback = BASE_DIR / "models"
    if (fallback / "saved_model.pb").exists():
        return fallback
    return LOCAL_MODEL_DIR


def load_local_model() -> Any:
    global model, model_load_error
    if model is not None:
        return model

    model_dir = resolve_saved_model_dir()
    if not (model_dir / "saved_model.pb").exists():
        model_load_error = f"saved_model.pb not found under {model_dir}"
        logger.error(model_load_error)
        raise FileNotFoundError(model_load_error)

    tf.keras.backend.clear_session()
    logger.info(f"Loading SavedModel via TFSMLayer from: {model_dir}")
    loaded = tf.keras.layers.TFSMLayer(str(model_dir), call_endpoint="serving_default")
    model = loaded
    model_load_error = None
    logger.info("SavedModel loaded successfully.")
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_local_model()
    except Exception as exc:
        logger.error(f"Startup model load failed: {exc}")
    yield
    logger.info("Shutting down app...")


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


@app.get("/", response_class=HTMLResponse)
def home():
    index_path = BASE_DIR / "templates" / "index.html"
    return index_path.read_text(encoding="utf-8")


@app.get("/health")
def health():
    model_dir = resolve_saved_model_dir()
    return {
        "status": "ok" if model is not None else "degraded",
        "service": "image-classifier-transfer",
        "model_loaded": model is not None,
        "model_path": str(model_dir),
        "model_load_error": model_load_error,
        "timestamp": time.time(),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        loaded_model = load_local_model()
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        result = predict_image(image, loaded_model)

        if not isinstance(result, dict) or result.get("class") in (None, "NA", ""):
            raise RuntimeError(f"Invalid prediction output from predict_image: {result}")

        confidence = float(result.get("confidence", 0.0))
        if np.isnan(confidence):
            raise RuntimeError("Model returned NaN confidence.")

        payload = {
            "class": str(result["class"]),
            "confidence": confidence,
        }
        infer_logger.info(f"{payload['class']} | {payload['confidence']:.4f}")
        return payload
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/predict failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model-info")
def model_info():
    loaded_model = load_local_model()
    model_dir = resolve_saved_model_dir()
    try:
        total_params = int(sum(tf.size(v).numpy() for v in loaded_model.trainable_weights))
    except Exception:
        total_params = "Unavailable"

    return {
        "model_path": str(model_dir),
        "input_shape": str(getattr(loaded_model, "input_shape", "Dynamic")),
        "output_shape": str(getattr(loaded_model, "output_shape", "Dynamic")),
        "total_params": total_params,
    }


@app.get("/request-count")
def request_count_endpoint():
    global request_count
    request_count += 1
    return {"total_requests_to_this_endpoint": request_count}


handler = Mangum(app, lifespan="auto")