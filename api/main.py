"""FastAPI service for pump anomaly detection.

Run:
    uvicorn api.main:app
    MODELS_DIR=/path/to/models uvicorn api.main:app --host 0.0.0.0 --port 8000
"""

import os

import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

import inference
from data_loader import PUMP_IDS

from .routing import ModelRegistry
from .schemas import HealthResponse, ModelInfo, ModelsResponse, PredictResponse

app = FastAPI(title="Pump Anomaly Detector", version="0.1.0")

_registry: ModelRegistry | None = None


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry(os.environ.get("MODELS_DIR", "models"))
    return _registry


def set_registry(registry: ModelRegistry) -> None:
    """Override the registry — used by tests."""
    global _registry
    _registry = registry


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        models_loaded=get_registry().list_available(),
    )


@app.get("/models", response_model=ModelsResponse)
def models():
    reg = get_registry()
    info: list[ModelInfo] = []
    for pid in PUMP_IDS:
        artifact = reg.get_supervised(pid)
        if artifact is None:
            continue
        info.append(ModelInfo(
            pump_id    = pid,
            model_name = artifact["model"],
            threshold  = artifact.get("threshold"),
            cv_f1      = artifact.get("cv_f1"),
            f1_test    = artifact.get("metrics", {}).get("f1_abnormal"),
        ))
    iforest = reg.get_iforest()
    if iforest is not None:
        info.append(ModelInfo(pump_id="all", model_name="iforest"))
    return ModelsResponse(models=info)


@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(
    audio:   UploadFile = File(...),
    pump_id: str        = Form(...),
):
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")
    try:
        result = inference.predict(audio_bytes, pump_id, get_registry())
    except sf.LibsndfileError as e:
        raise HTTPException(status_code=400, detail=f"Invalid audio: {e}")
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")
    return PredictResponse(**result)
