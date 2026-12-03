"""Pydantic request/response models for the FastAPI service."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class PredictResponse(BaseModel):
    label:      Literal["normal", "abnormal"]
    score:      float = Field(..., description="Probability (supervised) or decision score (iforest)")
    threshold:  float
    model_used: str
    pump_id:    str


class HealthResponse(BaseModel):
    status:        str
    models_loaded: list[str]


class ModelInfo(BaseModel):
    pump_id:    str
    model_name: str
    threshold:  Optional[float] = None
    cv_f1:      Optional[float] = None
    f1_test:    Optional[float] = None


class ModelsResponse(BaseModel):
    models: list[ModelInfo]
