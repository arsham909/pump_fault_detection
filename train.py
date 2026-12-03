"""Train one per-pump supervised anomaly detection model.

Feature vector is now 50-dim DSP (LFCC + spectral kurtosis + HF sub-band ratios +
spectral centroid), built per-channel over 8-channel WAVs and averaged across channels.
See features.py. Default model is RandomForest. Threshold is tuned on the val set
to maximize F1-abnormal; final metrics computed on the held-out test set.

Per-pump for now: 4 separate models (id_00, id_02, id_04, id_06).
Future: train_global() across all pumps for cross-pump anomaly detection (not implemented).

Usage:
    python train.py --pump id_00 --model rf
    python train.py --pump id_02 --model xgb --n-iter 50 --cache-dir .feature_cache
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from data_loader import build_manifest
from features import extract_features_batch
from features import feature_names as get_feature_names

PUMP_IDS = ["id_00", "id_02", "id_04", "id_06"]
MODEL_CHOICES = ["rf", "xgb", "svm", "logreg", "gbm"]


# ---------------------------------------------------------------------------
# Model + param-grid factory
# ---------------------------------------------------------------------------

def get_model(name: str, class_ratio: float = 1.0):
    """Return base sklearn estimator. class_ratio = n_normal / n_abnormal."""
    if name == "rf":
        return RandomForestClassifier(
            class_weight="balanced", random_state=42, n_jobs=-1
        )
    if name == "xgb":
        return XGBClassifier(
            scale_pos_weight=class_ratio,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
            verbosity=0,
        )
    if name == "svm":
        return SVC(
            kernel="rbf", probability=True, class_weight="balanced", random_state=42
        )
    if name == "logreg":
        return LogisticRegression(
            class_weight="balanced", random_state=42, max_iter=1000
        )
    if name == "gbm":
        return GradientBoostingClassifier(random_state=42)
    raise ValueError(f"Unknown model: {name!r}. Choose from {MODEL_CHOICES}")


def get_param_grid(name: str) -> dict:
    """Return RandomizedSearchCV param grid (pipeline-namespaced as model__)."""
    grids = {
        "rf": {
            "model__n_estimators": [100, 200, 500],
            "model__max_depth": [None, 10, 20, 50],
            "model__min_samples_split": [2, 5, 10],
            "model__max_features": ["sqrt", "log2"],
        },
        "xgb": {
            "model__n_estimators": [100, 300, 500],
            "model__max_depth": [3, 6, 10],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__subsample": [0.8, 1.0],
        },
        "svm": {
            "model__C": [0.1, 1, 10, 100],
            "model__gamma": ["scale", 0.01, 0.001],
        },
        "logreg": {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__solver": ["lbfgs", "saga"],
        },
        "gbm": {
            "model__n_estimators": [100, 200, 500],
            "model__max_depth": [3, 5, 10],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__subsample": [0.8, 1.0],
        },
    }
    if name not in grids:
        raise ValueError(f"Unknown model: {name!r}")
    return grids[name]


# ---------------------------------------------------------------------------
# ML logic (pure functions — testable without disk I/O)
# ---------------------------------------------------------------------------

def split_data(
    X: np.ndarray, y: np.ndarray, random_state: int = 42
) -> tuple[np.ndarray, ...]:
    """Stratified 70 / 15 / 15 split. Returns (X_train, X_val, X_test, y_train, y_val, y_test)."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def tune_threshold(pipeline, X_val: np.ndarray, y_val: np.ndarray) -> float:
    """Scan thresholds 0.10→0.90 (step 0.05); return one maximising F1-abnormal."""
    probs = pipeline.predict_proba(X_val)[:, 1]
    best_thresh, best_f1 = 0.5, 0.0
    for t in np.arange(0.10, 0.91, 0.05):
        preds = (probs >= t).astype(int)
        score = f1_score(y_val, preds, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1, best_thresh = score, float(round(t, 4))
    return best_thresh


def evaluate(
    pipeline, X_test: np.ndarray, y_test: np.ndarray, threshold: float
) -> dict:
    """Compute test-set metrics dict."""
    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_test, preds)
    return {
        "f1_abnormal": float(f1_score(y_test, preds, pos_label=1, zero_division=0)),
        "roc_auc":     float(roc_auc_score(y_test, probs)),
        "pr_auc":      float(average_precision_score(y_test, probs)),
        "threshold":   threshold,
        "confusion_matrix": cm.tolist(),
        "n_test":           int(len(y_test)),
        "n_abnormal_test":  int(y_test.sum()),
    }


# ---------------------------------------------------------------------------
# Core training (accepts pre-loaded arrays — used by tests and train_all.py)
# ---------------------------------------------------------------------------

def train_from_arrays(
    X: np.ndarray,
    y: np.ndarray,
    pump_id: str,
    model_name: str,
    output_dir: str | Path,
    n_iter: int = 30,
    random_state: int = 42,
) -> dict:
    """
    Train, tune, evaluate, save. Returns artifact dict.
    Accepts pre-extracted feature matrix so tests can inject synthetic data.
    """
    print(f"\n{'='*52}")
    print(f"  pump={pump_id}  model={model_name}  clips={len(X)}")
    print(f"{'='*52}")

    # Drop NaN rows (failed extractions)
    valid_mask = ~np.isnan(X).any(axis=1)
    X, y = X[valid_mask], y[valid_mask]
    print(f"Valid clips: {len(X)}  (dropped {(~valid_mask).sum()} NaN rows)")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, random_state)
    print(f"Split — train:{len(X_train)}  val:{len(X_val)}  test:{len(X_test)}")

    n_normal   = int((y_train == 0).sum())
    n_abnormal = int((y_train == 1).sum())
    class_ratio = n_normal / max(n_abnormal, 1)
    print(f"Train class ratio  normal:{n_normal}  abnormal:{n_abnormal}  ratio:{class_ratio:.1f}")

    estimator = get_model(model_name, class_ratio)
    pipeline  = Pipeline([("scaler", StandardScaler()), ("model", estimator)])

    search = RandomizedSearchCV(
        pipeline,
        get_param_grid(model_name),
        n_iter=n_iter,
        cv=5,
        scoring="f1",
        n_jobs=-1,
        random_state=random_state,
        verbose=1,
        refit=True,
        error_score="raise",
    )
    print(f"\nRandomizedSearchCV  n_iter={n_iter}  cv=5  scoring=f1 ...")
    search.fit(X_train, y_train)
    best = search.best_estimator_
    print(f"Best CV F1 : {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")

    threshold = tune_threshold(best, X_val, y_val)
    print(f"Tuned threshold (val): {threshold:.2f}")

    metrics = evaluate(best, X_test, y_test, threshold)
    print(f"\nTest set results:")
    print(f"  F1-abnormal : {metrics['f1_abnormal']:.4f}")
    print(f"  ROC-AUC     : {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC      : {metrics['pr_auc']:.4f}")
    print(f"  Confusion   : {metrics['confusion_matrix']}")

    artifact = {
        "pipeline":      best,
        "threshold":     threshold,
        "pump_id":       pump_id,
        "model":         model_name,
        "metrics":       metrics,
        "feature_names": get_feature_names(),
        "best_params":   search.best_params_,
        "cv_f1":         float(search.best_score_),
        "X_test":        X_test,
        "y_test":        y_test,
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    artifact_path = out / f"{pump_id}_{model_name}.joblib"
    save_artifact = {k: v for k, v in artifact.items() if k not in ("X_test", "y_test")}
    joblib.dump(save_artifact, artifact_path)
    print(f"\nSaved → {artifact_path}")

    metrics_path = out / f"{pump_id}_{model_name}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    return artifact


# ---------------------------------------------------------------------------
# Data loading + feature extraction (calls train_from_arrays)
# ---------------------------------------------------------------------------

def _load_or_extract(manifest_pump, cache_dir, pump_id):
    if cache_dir:
        cache_path = Path(cache_dir) / f"{pump_id}_features.joblib"
        if cache_path.exists():
            print(f"Loading cached features: {cache_path}")
            return joblib.load(cache_path)

    paths  = manifest_pump["path"].tolist()
    labels = manifest_pump["label_int"].values
    print(f"Extracting features for {len(paths)} clips ...")
    X, _ = extract_features_batch(paths, verbose=True)
    y    = np.array(labels)

    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cache_path = Path(cache_dir) / f"{pump_id}_features.joblib"
        joblib.dump((X, y), cache_path)
        print(f"Features cached → {cache_path}")

    return X, y


def train(
    pump_id: str,
    model_name: str,
    output_dir: str | Path = "models",
    n_iter: int = 30,
    cache_dir: str | Path | None = None,
) -> dict:
    manifest      = build_manifest()
    manifest_pump = manifest[manifest["pump_id"] == pump_id].reset_index(drop=True)
    print(f"Clips found: {dict(manifest_pump['label'].value_counts())}")
    X, y = _load_or_extract(manifest_pump, cache_dir, pump_id)
    return train_from_arrays(X, y, pump_id, model_name, output_dir, n_iter)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train one per-pump anomaly model")
    parser.add_argument("--pump",       required=True, choices=PUMP_IDS)
    parser.add_argument("--model",      default="rf",  choices=MODEL_CHOICES)
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--n-iter",     type=int, default=30)
    parser.add_argument("--cache-dir",  default=None,
                        help="Cache extracted features to skip re-extraction on reruns")
    args = parser.parse_args()

    train(
        pump_id    = args.pump,
        model_name = args.model,
        output_dir = args.output_dir,
        n_iter     = args.n_iter,
        cache_dir  = args.cache_dir,
    )


if __name__ == "__main__":
    main()
