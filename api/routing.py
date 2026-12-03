"""Model registry: discover, lazy-load, and cache trained model artifacts."""

import gc
import os
from pathlib import Path

import joblib

from data_loader import PUMP_IDS

# Cache size: 1 = strict single-slot eviction (low-memory VPS).
# Override via MODEL_CACHE_SIZE env var (e.g. 2 or 4 if RAM allows).
_CACHE_SIZE = int(os.environ.get("MODEL_CACHE_SIZE", "1"))


class ModelRegistry:
    """Maps pump_id → loaded artifact. Single-slot LRU eviction by default."""

    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)
        self._supervised: dict[str, dict] = {}
        self._iforest: dict | None = None
        self._iforest_loaded = False

    def _evict_if_full(self, keep: str) -> None:
        while len(self._supervised) >= _CACHE_SIZE:
            victim = next(iter(self._supervised))
            if victim == keep:
                break
            self._supervised.pop(victim, None)
            gc.collect()

    def get_supervised(self, pump_id: str) -> dict | None:
        if pump_id not in PUMP_IDS:
            return None
        if pump_id in self._supervised:
            return self._supervised[pump_id]
        candidates = sorted(self.models_dir.glob(f"{pump_id}_*.joblib"))
        candidates = [c for c in candidates if c.name != "general_iforest.joblib"]
        if not candidates:
            return None
        self._evict_if_full(keep=pump_id)
        artifact = joblib.load(candidates[0])
        self._supervised[pump_id] = artifact
        return artifact

    def get_iforest(self) -> dict | None:
        if self._iforest_loaded:
            return self._iforest
        path = self.models_dir / "general_iforest.joblib"
        self._iforest_loaded = True
        if not path.exists():
            return None
        self._iforest = joblib.load(path)
        return self._iforest

    def list_available(self) -> list[str]:
        """Scan disk for available models without loading them."""
        avail: list[str] = []
        for pid in PUMP_IDS:
            if any(self.models_dir.glob(f"{pid}_*.joblib")):
                avail.append(pid)
        if (self.models_dir / "general_iforest.joblib").exists():
            avail.append("general_iforest")
        return avail
