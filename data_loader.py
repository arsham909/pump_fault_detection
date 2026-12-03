"""Scan dataset directory and build a manifest DataFrame."""

from pathlib import Path

import pandas as pd

DATASET_ROOT = Path("/home/arsham/code/pump/0_dbpump/pump")
PUMP_IDS = ["id_00", "id_02", "id_04", "id_06"]
LABELS = ["normal", "abnormal"]


def build_manifest(dataset_root: Path = DATASET_ROOT) -> pd.DataFrame:
    """Return DataFrame with columns: path, pump_id, label, label_int."""
    records = []
    for pump_id in PUMP_IDS:
        for label in LABELS:
            folder = dataset_root / pump_id / label
            if not folder.exists():
                continue
            for wav_path in sorted(folder.glob("*.wav")):
                records.append({
                    "path": str(wav_path),
                    "pump_id": pump_id,
                    "label": label,
                })
    df = pd.DataFrame(records) if records else pd.DataFrame(columns=["path", "pump_id", "label"])
    df["label_int"] = (df["label"] == "abnormal").astype(int)
    return df


if __name__ == "__main__":
    manifest = build_manifest()
    print(manifest.groupby(["pump_id", "label"]).size().to_string())
    print(f"\nTotal clips: {len(manifest)}")
