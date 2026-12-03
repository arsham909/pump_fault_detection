"""Generate evaluation plots for trained model artifacts."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay


def plot_confusion_matrix(cm, pump_id: str, model_name: str, output_dir: str | Path) -> Path:
    """Save confusion matrix PNG. cm is list-of-lists from artifact['metrics']."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(
        confusion_matrix=np.array(cm),
        display_labels=["normal", "abnormal"],
    ).plot(ax=ax, colorbar=False)
    ax.set_title(f"{pump_id} — {model_name}")
    path = out / f"{pump_id}_{model_name}_confusion.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc(
    pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    pump_id: str,
    model_name: str,
    output_dir: str | Path,
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(pipeline, X_test, y_test, ax=ax, pos_label=1)
    ax.set_title(f"ROC — {pump_id} {model_name}")
    path = out / f"{pump_id}_{model_name}_roc.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_pr(
    pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    pump_id: str,
    model_name: str,
    output_dir: str | Path,
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_estimator(pipeline, X_test, y_test, ax=ax, pos_label=1)
    ax.set_title(f"PR Curve — {pump_id} {model_name}")
    path = out / f"{pump_id}_{model_name}_pr.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_all(artifact: dict, output_dir: str | Path) -> list[Path]:
    """Generate confusion matrix, ROC, and PR curve PNGs for one supervised artifact."""
    pump_id    = artifact["pump_id"]
    model_name = artifact["model"]
    pipeline   = artifact["pipeline"]
    X_test     = artifact["X_test"]
    y_test     = artifact["y_test"]
    cm         = artifact["metrics"]["confusion_matrix"]

    return [
        plot_confusion_matrix(cm, pump_id, model_name, output_dir),
        plot_roc(pipeline, X_test, y_test, pump_id, model_name, output_dir),
        plot_pr(pipeline, X_test, y_test, pump_id, model_name, output_dir),
    ]
