"""Train all 5 models: 4 per-pump supervised + 1 general IsolationForest.

Usage:
    python train_all.py
    python train_all.py --model xgb --n-iter 50 --cache-dir .feature_cache
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from data_loader import build_manifest, PUMP_IDS
from evaluate import plot_all
from features import extract_features_batch
from train import MODEL_CHOICES, train_from_arrays


def train_iforest_from_arrays(X_normal: np.ndarray, output_dir: str | Path) -> dict:
    """Train IsolationForest on normal-only clips. Pure ML — no filesystem reads."""
    print(f"\n{'='*52}")
    print(f"  General IsolationForest  n_normal={len(X_normal)}")
    print(f"{'='*52}")

    iforest = IsolationForest(n_estimators=200, contamination="auto", random_state=42)
    iforest.fit(X_normal)
    print("IsolationForest fitted.")

    artifact = {
        "model":          iforest,
        "pump_id":        "all",
        "model_name":     "iforest",
        "n_normal_clips": len(X_normal),
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_path = out / "general_iforest.joblib"
    joblib.dump(artifact, save_path)
    print(f"Saved → {save_path}")

    return artifact


def train_all_from_arrays(
    pump_datasets: dict[str, tuple],
    X_all_normal: np.ndarray,
    model_name: str,
    output_dir: str | Path,
    n_iter: int = 30,
    plots_dir: str | Path | None = None,
) -> dict:
    """
    Orchestrator accepting pre-loaded arrays (test-injectable).
    pump_datasets: {pump_id: (X, y)}  — all classes per pump
    X_all_normal:  feature matrix of normal-only clips from all pumps combined
    """
    results: dict = {}

    for pump_id, (X, y) in pump_datasets.items():
        artifact = train_from_arrays(X, y, pump_id, model_name, output_dir, n_iter)
        results[pump_id] = {
            "model":       model_name,
            "metrics":     artifact["metrics"],
            "best_params": artifact["best_params"],
            "cv_f1":       artifact["cv_f1"],
        }
        if plots_dir:
            plot_all(artifact, plots_dir)

    iforest_artifact = train_iforest_from_arrays(X_all_normal, output_dir)
    results["general"] = {
        "model":          "iforest",
        "n_normal_clips": iforest_artifact["n_normal_clips"],
    }

    report_path = Path(output_dir) / "metrics_report.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nMetrics report → {report_path}")

    return results


def _load_or_extract_paths(
    paths: list[str],
    labels: np.ndarray,
    cache_dir: str | Path | None,
    cache_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    if cache_dir:
        cp = Path(cache_dir) / f"{cache_key}_features.joblib"
        if cp.exists():
            print(f"Loading cached features: {cp}")
            return joblib.load(cp)

    X, _ = extract_features_batch(paths, verbose=True)
    y = np.array(labels)

    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cp = Path(cache_dir) / f"{cache_key}_features.joblib"
        joblib.dump((X, y), cp)
        print(f"Features cached → {cp}")

    return X, y


def train_all(
    model_name: str,
    output_dir: str | Path,
    n_iter: int,
    cache_dir: str | Path | None,
    plots_dir: str | Path | None,
) -> dict:
    manifest = build_manifest()

    pump_datasets: dict = {}
    for pump_id in PUMP_IDS:
        sub = manifest[manifest["pump_id"] == pump_id].reset_index(drop=True)
        print(f"\nLoading {pump_id}: {dict(sub['label'].value_counts())}")
        X, y = _load_or_extract_paths(
            sub["path"].tolist(),
            sub["label_int"].values,
            cache_dir,
            pump_id,
        )
        pump_datasets[pump_id] = (X, y)

    normal_sub = manifest[manifest["label"] == "normal"]
    print(f"\nLoading all normal clips: {len(normal_sub)}")
    X_normal, _ = _load_or_extract_paths(
        normal_sub["path"].tolist(),
        np.zeros(len(normal_sub), dtype=int),
        cache_dir,
        "all_normal",
    )

    return train_all_from_arrays(
        pump_datasets, X_normal, model_name, output_dir, n_iter, plots_dir
    )


def main():
    p = argparse.ArgumentParser(description="Train all 5 pump anomaly models")
    p.add_argument("--model",      default="rf",          choices=MODEL_CHOICES)
    p.add_argument("--output-dir", default="models")
    p.add_argument("--n-iter",     type=int, default=30)
    p.add_argument("--cache-dir",  default=None)
    p.add_argument("--plots-dir",  default="models/plots")
    args = p.parse_args()

    train_all(
        model_name = args.model,
        output_dir = args.output_dir,
        n_iter     = args.n_iter,
        cache_dir  = args.cache_dir,
        plots_dir  = args.plots_dir,
    )


if __name__ == "__main__":
    main()
