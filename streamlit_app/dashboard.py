"""Streamlit dashboard for pump anomaly detection.

Run:
    streamlit run streamlit_app/dashboard.py
    API_URL=http://api:8000 streamlit run streamlit_app/dashboard.py
"""

import io
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import requests
import scipy.fftpack
import soundfile as sf
import streamlit as st

from features import (
    _LINEAR_BANK,
    _apply_hpf,
    _stft_power,
    _hf_band_ratios,
    HF_BANDS_HZ,
    HOP_LENGTH,
    HPF_CUTOFF,
    N_FFT,
    N_LFCC,
    SR,
)

API_URL = os.environ.get("API_URL", "http://localhost:8000")
PUMP_IDS = ["id_00", "id_02", "id_04", "id_06"]
SAMPLE_DIR = Path(os.environ.get(
    "SAMPLE_DIR",
    "/home/arsham/code/pump/0_dbpump/pump",
))


st.set_page_config(
    page_title="Pump Anomaly Detector",
    page_icon="🔧",
    layout="wide",
)


@st.cache_data(ttl=30)
def fetch_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"status": f"error: {e}", "models_loaded": []}


@st.cache_data(ttl=30)
def fetch_models():
    try:
        r = requests.get(f"{API_URL}/models", timeout=5)
        r.raise_for_status()
        return r.json().get("models", [])
    except Exception:
        return []


def call_predict(audio_bytes: bytes, filename: str, pump_id: str) -> dict:
    files = {"audio": (filename, audio_bytes, "audio/wav")}
    data = {"pump_id": pump_id}
    r = requests.post(f"{API_URL}/predict", files=files, data=data, timeout=30)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------------------
# DSP-aligned visualizations
# ---------------------------------------------------------------------------

def _prep_power(y: np.ndarray, sr: int) -> np.ndarray:
    """Mono y (N,) -> HPF -> STFT power (1, F, T). Cached-safe pure function."""
    y2 = y[np.newaxis, :].astype(np.float32)
    y_hpf = _apply_hpf(y2, sr)
    return _stft_power(y_hpf)  # (1, F, T)


def plot_waveform(y: np.ndarray, sr: int):
    fig, ax = plt.subplots(figsize=(10, 2))
    times = np.arange(len(y)) / sr
    ax.plot(times, y, linewidth=0.4, color="#2196F3")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_linear_spectrogram(power: np.ndarray, sr: int):
    """Post-HPF linear-Hz power spectrogram. power shape (1, F, T)."""
    p = power[0]  # (F, T)
    p_db = 10 * np.log10(p + 1e-10)
    fig, ax = plt.subplots(figsize=(10, 3))
    img = librosa.display.specshow(
        p_db,
        sr=sr,
        hop_length=HOP_LENGTH,
        n_fft=N_FFT,
        x_axis="time",
        y_axis="linear",
        fmin=HPF_CUTOFF,
        fmax=sr // 2,
        ax=ax,
        cmap="magma",
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(f"Linear Spectrogram — post-HPF ({HPF_CUTOFF} Hz – {sr//2} Hz)")
    ax.set_ylim(HPF_CUTOFF, sr // 2)
    fig.tight_layout()
    return fig


def plot_lfcc_heatmap(power: np.ndarray):
    """LFCC cepstrogram (20 coeffs × T frames). power shape (1, F, T)."""
    # (64, T) filter bank response
    band_pow = np.einsum("bf,ft->bt", _LINEAR_BANK, power[0])
    log_band = np.log(band_pow + 1e-10)
    # DCT-II along band axis -> (T, N_LFCC) -> transpose (N_LFCC, T)
    cep = scipy.fftpack.dct(log_band.T, type=2, norm="ortho")[:, :N_LFCC].T
    fig, ax = plt.subplots(figsize=(10, 2.5))
    img = librosa.display.specshow(
        cep,
        x_axis="time",
        hop_length=HOP_LENGTH,
        sr=SR,
        ax=ax,
        cmap="coolwarm",
    )
    fig.colorbar(img, ax=ax)
    ax.set_ylabel("LFCC coeff")
    ax.set_title("LFCC Cepstrogram — 20 coefficients, linear 1–8 kHz bank")
    fig.tight_layout()
    return fig


def plot_hf_band_ratios(power: np.ndarray):
    """Horizontal bar chart of 4 HF sub-band energy ratios. power shape (1, F, T)."""
    ratios = _hf_band_ratios(power)[0]  # (4,)
    labels = [f"{lo/1000:.2f}–{hi/1000:.2f} kHz" for lo, hi in HF_BANDS_HZ]
    colors = plt.cm.RdYlGn_r(ratios)
    fig, ax = plt.subplots(figsize=(4, 2.5))
    bars = ax.barh(labels, ratios, color=colors)
    ax.set_xlim(0, max(ratios.max() * 1.15, 0.5))
    ax.set_xlabel("Energy ratio")
    ax.set_title("HF Sub-band Energy")
    for bar, val in zip(bars, ratios):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    return fig


def render_dsp_plots(y: np.ndarray, sr: int):
    """Render waveform + linear spectrogram + LFCC + HF bands for audio y."""
    power = _prep_power(y, sr)

    fig_wf = plot_waveform(y, sr)
    st.pyplot(fig_wf)
    plt.close(fig_wf)

    col_spec, col_bands = st.columns([2, 1])
    fig_spec = plot_linear_spectrogram(power, sr)
    col_spec.pyplot(fig_spec)
    plt.close(fig_spec)

    fig_bands = plot_hf_band_ratios(power)
    col_bands.pyplot(fig_bands)
    plt.close(fig_bands)

    fig_cep = plot_lfcc_heatmap(power)
    st.pyplot(fig_cep)
    plt.close(fig_cep)
    plt.close("all")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def list_sample_files(pump_id: str, label: str, limit: int = 8):
    folder = SAMPLE_DIR / pump_id / label
    if not folder.exists():
        return []
    return sorted(folder.glob("*.wav"))[:limit]


def render_prediction(result: dict):
    label = result["label"]
    score = result["score"]
    threshold = result["threshold"]
    model_used = result["model_used"]

    if label == "abnormal":
        st.error(f"⚠ ABNORMAL — score {score:.3f} (threshold {threshold:.2f})")
    else:
        st.success(f"✓ NORMAL — score {score:.3f} (threshold {threshold:.2f})")

    col_a, col_b = st.columns(2)
    col_a.metric("Model", model_used)
    col_b.metric("Score", f"{score:.4f}")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("🔧 Pump Anomaly")
st.sidebar.caption(f"API: `{API_URL}`")

health = fetch_health()
status_label = "🟢 OK" if health.get("status") == "ok" else "🔴 DOWN"
st.sidebar.write(f"**API status:** {status_label}")
st.sidebar.write(f"**Models loaded:** {len(health.get('models_loaded', []))}")

with st.sidebar.expander("Available models"):
    models = fetch_models()
    if not models:
        st.write("No models — train via `python train_all.py`")
    for m in models:
        f1 = m.get("f1_test")
        f1_str = f"F1={f1:.2f}" if f1 is not None else "—"
        st.write(f"`{m['pump_id']}` · {m['model_name']} · {f1_str}")

with st.sidebar.expander("DSP pipeline"):
    st.markdown(f"""
- **HPF**: Butterworth 4th-order, {HPF_CUTOFF} Hz (zero-phase)
- **Features**: LFCC ×20 (mean+std), spectral kurtosis ×4, HF sub-band ratios ×4, centroid ×2 → **50 dims**
- **Model**: RandomForest per pump (70/15/15 split, n_iter=30, CV=5)
    """)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

st.title("🔧 Industrial Pump Anomaly Detector")
st.caption(
    "Acoustic anomaly detection via DSP pipeline: Butterworth HPF → linear LFCC → "
    "spectral kurtosis → HF sub-band energy ratios → spectral centroid. "
    "Per-pump RandomForest, 50-dim feature vector."
)

tab_upload, tab_samples, tab_metrics = st.tabs(
    ["Upload", "Try a sample", "Model metrics"]
)

# --- Upload tab ---
with tab_upload:
    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded = st.file_uploader(
            "Upload pump WAV (10s, 16kHz, 8-channel or mono)", type=["wav"]
        )
    with col2:
        pump_id = st.selectbox("Pump ID", PUMP_IDS, index=0, key="up_pid")

    if uploaded is not None:
        audio_bytes = uploaded.read()
        st.audio(audio_bytes, format="audio/wav")

        try:
            y, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != SR:
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
                sr = SR
            render_dsp_plots(y, sr)
        except Exception as e:
            st.warning(f"Could not visualize: {e}")

        if st.button("Run prediction", type="primary", key="up_btn"):
            with st.spinner("Calling /predict ..."):
                try:
                    result = call_predict(audio_bytes, uploaded.name, pump_id)
                    render_prediction(result)
                    with st.expander("Raw response"):
                        st.json(result)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

# --- Sample tab ---
with tab_samples:
    st.write(
        "Pick a clip from the MIMII dataset and run it through the API. "
        "Compare normal vs abnormal DSP signatures side-by-side."
    )
    s_col1, s_col2 = st.columns(2)
    sample_pump = s_col1.selectbox("Pump ID", PUMP_IDS, index=0, key="s_pid")
    sample_label = s_col2.selectbox(
        "Expected label", ["normal", "abnormal"], index=1, key="s_lbl"
    )

    samples = list_sample_files(sample_pump, sample_label)
    if not samples:
        st.warning(
            f"No samples at `{SAMPLE_DIR / sample_pump / sample_label}`. "
            "Set SAMPLE_DIR env or mount dataset volume."
        )
    else:
        choice = st.selectbox(
            "Sample file", [p.name for p in samples], key="s_file"
        )
        chosen = next(p for p in samples if p.name == choice)
        audio_bytes = chosen.read_bytes()
        st.audio(audio_bytes, format="audio/wav")

        try:
            y, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != SR:
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
                sr = SR
            render_dsp_plots(y, sr)
        except Exception as e:
            st.warning(f"Could not visualize: {e}")

        if st.button("Run prediction", type="primary", key="s_btn"):
            with st.spinner("Calling /predict ..."):
                try:
                    result = call_predict(audio_bytes, chosen.name, sample_pump)
                    render_prediction(result)
                    expected = sample_label
                    actual = result["label"]
                    match = "✓ correct" if expected == actual else "✗ mismatch"
                    st.caption(
                        f"Expected: **{expected}** | Predicted: **{actual}** | {match}"
                    )
                    with st.expander("Raw response"):
                        st.json(result)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

# --- Metrics tab ---
with tab_metrics:
    st.write(
        "Test-set metrics from `models/metrics_report.json` "
        "(stratified 70/15/15 split, RandomizedSearchCV n_iter=30, 5-fold CV)."
    )
    metrics_path = Path(os.environ.get("METRICS_REPORT", "models/metrics_report.json"))
    if metrics_path.exists():
        import json
        report = json.loads(metrics_path.read_text())
        rows = []
        for pid, body in report.items():
            if pid == "general":
                continue
            m = body.get("metrics", {})
            rows.append({
                "Pump": pid,
                "Model": body.get("model"),
                "F1 abnormal": round(m.get("f1_abnormal", 0), 3),
                "ROC-AUC": round(m.get("roc_auc", 0), 3),
                "PR-AUC": round(m.get("pr_auc", 0), 3),
                "Threshold": m.get("threshold"),
                "Test n": m.get("n_test"),
            })
        st.dataframe(rows, width="stretch")

        avg_f1 = np.mean([r["F1 abnormal"] for r in rows]) if rows else 0
        st.metric("Average F1 (abnormal class)", f"{avg_f1:.3f}")
    else:
        st.info(
            f"No metrics at `{metrics_path}` — run `python train_all.py` first."
        )

st.divider()
st.caption(
    "Stack: Python · scipy · librosa · scikit-learn · FastAPI · Streamlit. "
    "DSP pipeline: Butterworth HPF → linear LFCC → spectral kurtosis → HF sub-band ratios."
)
