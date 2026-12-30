import io
import os
import tarfile
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import boto3
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from mangum import Mangum
from PIL import Image, UnidentifiedImageError
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

IS_LAMBDA = bool(os.getenv("AWS_LAMBDA_FUNCTION_NAME"))
RUNTIME_BASE = Path("/tmp") if IS_LAMBDA else BASE_DIR


def _resolve_model_dir() -> Path:
    configured = os.getenv("MODEL_DIR")
    if configured and not (IS_LAMBDA and configured.startswith(("C:/", "C:\\"))):
        target = Path(configured)
    elif IS_LAMBDA:
        target = Path("/tmp/models/best_model_savedmodel")
    else:
        target = RUNTIME_BASE / "models" / "best_model_savedmodel"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _resolve_log_dir() -> Path:
    configured = os.getenv("LOG_DIR")
    if configured and not (IS_LAMBDA and configured.startswith(("C:/", "C:\\"))):
        target = Path(configured)
    elif IS_LAMBDA:
        target = Path("/tmp/logs")
    else:
        target = RUNTIME_BASE / "logs"
    target.mkdir(parents=True, exist_ok=True)
    return target


LOCAL_MODEL_DIR = _resolve_model_dir()
LOG_DIR = _resolve_log_dir()

try:
    from logger_utils import setup_logger
except ImportError:
    import logging

    def setup_logger(name: str, log_file: str | None = None) -> logging.Logger:
        log = logging.getLogger(name)
        if not log.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            log.addHandler(handler)
            log.setLevel(logging.INFO)
        return log


if IS_LAMBDA:
    logger = setup_logger("app", log_file=None)
    infer_logger = setup_logger("inference", log_file=None)
else:
    logger = setup_logger("app", str(LOG_DIR / "app.log"))
    infer_logger = setup_logger("inference", str(LOG_DIR / "inference.log"))

# Import inference helper after env/dir guards so import-time side effects stay controlled.
from inference import predict_image  # noqa: E402

MODEL_BUCKET = os.getenv("MODEL_S3_BUCKET", "")
MODEL_S3_KEY = os.getenv("MODEL_S3_KEY", "")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024

_model: Any = None


def _find_saved_model_dir() -> Path | None:
    if (LOCAL_MODEL_DIR / "saved_model.pb").exists():
        return LOCAL_MODEL_DIR
    for candidate in LOCAL_MODEL_DIR.rglob("saved_model.pb"):
        return candidate.parent
    return None


def _download_model_from_s3() -> Path:
    existing = _find_saved_model_dir()
    if existing is not None:
        return existing

    if not MODEL_BUCKET or not MODEL_S3_KEY:
        raise RuntimeError("MODEL_S3_BUCKET and MODEL_S3_KEY must be set when local model is absent.")

    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "eu-west-1"
    s3 = boto3.client("s3", region_name=region)

    archive_path = Path("/tmp/model_archive")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading s3://%s/%s to %s", MODEL_BUCKET, MODEL_S3_KEY, archive_path)
    s3.download_file(MODEL_BUCKET, MODEL_S3_KEY, str(archive_path))

    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(LOCAL_MODEL_DIR)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf_archive:
            tf_archive.extractall(LOCAL_MODEL_DIR)

    resolved = _find_saved_model_dir()
    if resolved is None:
        raise RuntimeError(f"saved_model.pb not found under {LOCAL_MODEL_DIR} after extraction.")
    return resolved


def _load_saved_model(model_path: Path) -> Any:
    # Prefer Keras 3 TFSMLayer when available so it matches inference.py's calling convention.
    keras_layer_cls = getattr(getattr(tf.keras, "layers", None), "TFSMLayer", None)
    if keras_layer_cls is not None:
        endpoint = "serving_default"
        return keras_layer_cls(str(model_path), call_endpoint=endpoint)
    return tf.saved_model.load(str(model_path))


def get_model() -> Any:
    global _model
    if _model is None:
        model_path = _download_model_from_s3()
        logger.info("Loading TensorFlow model from %s", model_path)
        _model = _load_saved_model(model_path)
    return _model


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(title="Cats vs Dogs Classifier", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/", response_class=HTMLResponse)
def root(request: Request):
    index_file = TEMPLATES_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="templates/index.html not found.")
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/health")
def health() -> dict[str, str]:
    model_ready = _find_saved_model_dir() is not None or _model is not None
    return {
        "status": "ok",
        "model_loaded": str(model_ready).lower(),
        "log_dir": str(LOG_DIR),
    }


@app.post("/predict")
async def predict(
    request: Request,
    file: UploadFile | None = File(default=None),
    image: UploadFile | None = File(default=None),
) -> JSONResponse:
    upload = file or image
    if upload is None:
        raise HTTPException(status_code=422, detail="Provide an image in multipart field 'file' or 'image'.")

    if upload.content_type and not upload.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail=f"Expected image/* content type, got {upload.content_type}.")

    raw_bytes = await upload.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_image = img.convert("RGB").copy()
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Unsupported or corrupted image file.") from exc

    try:
        model = get_model()
        result = predict_image(rgb_image, model)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed for request %s", request.headers.get("x-amzn-requestid", "local"))
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    predicted_class = str(result.get("class", "unknown"))
    confidence = float(result.get("confidence", 0.0))
    infer_logger.info("Predicted %s (confidence=%.4f, file=%s)", predicted_class, confidence, upload.filename)

    return JSONResponse({
        "prediction": predicted_class,
        "class": predicted_class,
        "confidence": round(confidence, 4),
        "filename": upload.filename,
    })


handler = Mangum(app, lifespan="off")