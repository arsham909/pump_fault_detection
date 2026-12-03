"""Inference logic: audio bytes → prediction dict.

Pure prediction code — no FastAPI. Used by api/main.py and streamlit dashboard.
"""

import io
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from features import SR, extract_features


def bytes_to_audio(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes → mono float32 array at 16kHz."""
    y, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y.astype(np.float32), SR


def predict(audio_bytes: bytes, pump_id: str, registry) -> dict[str, Any]:
    """Run inference on raw WAV bytes for given pump_id.

    Routes to the supervised model when pump_id is known, falls back to the
    general IsolationForest otherwise.
    """
    y, sr = bytes_to_audio(audio_bytes)
    x = extract_features(y, sr).reshape(1, -1)

    artifact = registry.get_supervised(pump_id)
    if artifact is not None:
        prob = float(artifact["pipeline"].predict_proba(x)[0, 1])
        threshold = float(artifact["threshold"])
        return {
            "label":      "abnormal" if prob >= threshold else "normal",
            "score":      prob,
            "threshold":  threshold,
            "model_used": f"{artifact['pump_id']}_{artifact['model']}",
            "pump_id":    pump_id,
        }

    iforest = registry.get_iforest()
    if iforest is None:
        raise RuntimeError("No models available — train models before serving")

    score = float(iforest["model"].decision_function(x)[0])
    return {
        "label":      "abnormal" if score < 0 else "normal",
        "score":      score,
        "threshold":  0.0,
        "model_used": "general_iforest",
        "pump_id":    pump_id,
    }
