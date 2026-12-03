"""Feature extraction: WAV -> 50-dim DSP vector for supervised anomaly detection.

Pipeline (per clip, 8-channel @ 16 kHz):
    1. multichannel load (C, N)
    2. 4th-order Butterworth HPF, fc=1000 Hz, zero-phase (sosfiltfilt)
    3. STFT power spectrum per channel
    4. LFCC (20 coeffs) on linear filter bank 1-8 kHz, mean+std over time -> (40,)
    5. spectral kurtosis per frame, mean/std/max/p95 -> (4,)
    6. HF sub-band energy ratios (4 bands, 1.0/2.75/4.5/6.25/8.0 kHz) -> (4,)
    7. spectral centroid mean+std -> (2,)
    8. concatenate -> (50,) np.float32  (per-channel features averaged across 8 channels)
"""

from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import scipy.fftpack
import scipy.signal
import scipy.stats
import soundfile as sf
from joblib import Parallel, delayed

# === CONSTANTS ===
SR = 16000
N_FFT = 2048
HOP_LENGTH = 512
HPF_CUTOFF = 1000           # Hz, removes factory-floor noise / mains / HVAC
HPF_ORDER = 4
N_LFCC = 20
N_LINEAR_BANDS = 64         # linear filter bank size, 1k..8k Hz
HF_BANDS_HZ = [
    (1000.0, 2750.0),
    (2750.0, 4500.0),
    (4500.0, 6250.0),
    (6250.0, 8000.0),
]
FMAX = SR // 2              # 8000 Hz, used for filter bank upper edge


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _load_multichannel(path: str | Path) -> np.ndarray:
    """Load WAV as (C, N) float32. Resamples to SR if needed. Always returns 2-D."""
    data, sr_in = sf.read(str(path), always_2d=True, dtype="float32")
    # soundfile returns (N, C); transpose to (C, N)
    y = data.T
    if sr_in != SR:
        y = np.stack([librosa.resample(y[c], orig_sr=sr_in, target_sr=SR) for c in range(y.shape[0])])
    return np.ascontiguousarray(y, dtype=np.float32)


def load_audio(path: str | Path) -> Tuple[np.ndarray, int]:
    """Load WAV; return (multichannel_array (C, N), SR)."""
    return _load_multichannel(path), SR


# ---------------------------------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------------------------------

def _apply_hpf(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """4th-order Butterworth high-pass filter at HPF_CUTOFF Hz, zero-phase per channel.

    Input shape (C, N) or (N,); output same shape, dtype float32.
    Uses scipy.signal.sosfiltfilt for zero group-delay (no smearing of impulsive faults).
    """
    sos = scipy.signal.butter(HPF_ORDER, HPF_CUTOFF, btype="high", fs=sr, output="sos")
    if y.ndim == 1:
        return scipy.signal.sosfiltfilt(sos, y).astype(np.float32)
    out = np.empty_like(y, dtype=np.float32)
    for c in range(y.shape[0]):
        out[c] = scipy.signal.sosfiltfilt(sos, y[c]).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# FEATURE BLOCKS
# ---------------------------------------------------------------------------

_HANN_WINDOW = np.hanning(N_FFT).astype(np.float32)


def _stft_power(y_multi: np.ndarray) -> np.ndarray:
    """Batched STFT power, all channels in one rfft call. (C, N) -> (C, F=N_FFT//2+1, T)."""
    C, N = y_multi.shape
    # center-pad like librosa default
    pad = N_FFT // 2
    y_pad = np.pad(y_multi, ((0, 0), (pad, pad)), mode="reflect")
    # sliding window -> (C, T, N_FFT)
    frames = np.lib.stride_tricks.sliding_window_view(y_pad, N_FFT, axis=1)[:, ::HOP_LENGTH, :]
    frames = frames.copy() * _HANN_WINDOW[np.newaxis, np.newaxis, :]
    # batch rfft: (C, T, F_complex) -> power (C, T, F) -> transpose (C, F, T)
    spec = np.fft.rfft(frames, axis=2)
    return (spec.real ** 2 + spec.imag ** 2).transpose(0, 2, 1).astype(np.float32)


def _build_linear_filter_bank(n_bands: int, n_fft: int, sr: int,
                              fmin: float, fmax: float) -> np.ndarray:
    """Triangular filters equally spaced in Hz over [fmin, fmax]. Returns (n_bands, F)."""
    F = n_fft // 2 + 1
    bin_freqs = np.linspace(0, sr / 2, F)
    edges = np.linspace(fmin, fmax, n_bands + 2)  # n_bands+2 edges -> n_bands triangles
    bank = np.zeros((n_bands, F), dtype=np.float32)
    for b in range(n_bands):
        lo, ctr, hi = edges[b], edges[b + 1], edges[b + 2]
        rising = (bin_freqs - lo) / max(ctr - lo, 1e-9)
        falling = (hi - bin_freqs) / max(hi - ctr, 1e-9)
        bank[b] = np.clip(np.minimum(rising, falling), 0.0, None)
    # peak-normalize each filter so output magnitude isn't band-width dependent
    peaks = bank.max(axis=1, keepdims=True)
    peaks[peaks == 0] = 1.0
    bank /= peaks
    return bank


_LINEAR_BANK = _build_linear_filter_bank(N_LINEAR_BANDS, N_FFT, SR, HPF_CUTOFF, FMAX)


def _lfcc(power_spec: np.ndarray) -> np.ndarray:
    """LFCC on linear bank 1-8 kHz. Input (C, F, T) -> output (C, 40)  [20 mean + 20 std]."""
    C, _, T = power_spec.shape
    # bank @ power -> (C, n_bands, T)
    band_pow = np.einsum("bf,cft->cbt", _LINEAR_BANK, power_spec)
    log_band = np.log(band_pow + 1e-10)
    # DCT-II along band axis, keep first N_LFCC coeffs
    cep = scipy.fftpack.dct(log_band, type=2, axis=1, norm="ortho")[:, :N_LFCC, :]  # (C, 20, T)
    mean = cep.mean(axis=2)
    std = cep.std(axis=2)
    return np.concatenate([mean, std], axis=1).astype(np.float32)  # (C, 40)


def _spectral_kurtosis(power_spec: np.ndarray) -> np.ndarray:
    """Per-frame spectral kurtosis across freq, then time-aggregate. (C, F, T) -> (C, 4)."""
    # kurtosis across freq axis -> (C, T)
    sk = scipy.stats.kurtosis(power_spec, axis=1, fisher=True, bias=False, nan_policy="omit")
    sk = np.nan_to_num(sk, nan=0.0, posinf=0.0, neginf=0.0)
    mean = sk.mean(axis=-1)
    std = sk.std(axis=-1)
    mx = sk.max(axis=-1)
    p95 = np.percentile(sk, 95, axis=-1)
    return np.stack([mean, std, mx, p95], axis=1).astype(np.float32)  # (C, 4)


def _hf_band_ratios(power_spec: np.ndarray) -> np.ndarray:
    """Energy fraction per HF sub-band relative to total 1-8 kHz energy. (C, F, T) -> (C, 4)."""
    C, F, _ = power_spec.shape
    # bin index for a given Hz: floor(hz * N_FFT / SR)
    def hz_to_bin(hz: float) -> int:
        return int(np.floor(hz * N_FFT / SR))
    total_lo, total_hi = hz_to_bin(HF_BANDS_HZ[0][0]), hz_to_bin(HF_BANDS_HZ[-1][1])
    total = power_spec[:, total_lo:total_hi + 1, :].sum(axis=(1, 2))  # (C,)
    total = np.where(total == 0, 1e-10, total)
    out = np.empty((C, len(HF_BANDS_HZ)), dtype=np.float32)
    for i, (lo_hz, hi_hz) in enumerate(HF_BANDS_HZ):
        lo, hi = hz_to_bin(lo_hz), hz_to_bin(hi_hz)
        band_e = power_spec[:, lo:hi + 1, :].sum(axis=(1, 2))
        out[:, i] = (band_e / total).astype(np.float32)
    return out


def _spectral_centroid(power_spec: np.ndarray, sr: int = SR) -> np.ndarray:
    """Vectorized spectral centroid from power spec. (C, F, T) -> (C, 2)."""
    freqs = np.linspace(0, sr / 2, power_spec.shape[1]).astype(np.float32)
    # weighted mean of freq across F per frame: (C, T)
    denom = power_spec.sum(axis=1) + 1e-10
    cents = (freqs[np.newaxis, :, np.newaxis] * power_spec).sum(axis=1) / denom
    return np.stack([cents.mean(axis=1), cents.std(axis=1)], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# PUBLIC API
# ---------------------------------------------------------------------------

def extract_features(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Return 50-dim feature vector. Accepts mono (N,) or multichannel (C, N).

    Order: lfcc(40) | spectral_kurtosis(4) | hf_band_ratios(4) | centroid(2)
    """
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y[np.newaxis, :]            # (1, N)
    elif y.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D audio, got shape {y.shape}")

    y_hpf = _apply_hpf(y, sr)
    power = _stft_power(y_hpf)          # (C, F, T)

    lfcc_cf = _lfcc(power).mean(axis=0)                     # (40,)
    sk_cf = _spectral_kurtosis(power).mean(axis=0)          # (4,)
    hf_cf = _hf_band_ratios(power).mean(axis=0)             # (4,)
    cent_cf = _spectral_centroid(power, sr).mean(axis=0)     # (2,)

    return np.concatenate([lfcc_cf, sk_cf, hf_cf, cent_cf]).astype(np.float32)


def feature_names() -> list[str]:
    """Names matching extract_features() output order."""
    lfcc_mean = [f"lfcc_mean_{i}" for i in range(N_LFCC)]
    lfcc_std = [f"lfcc_std_{i}" for i in range(N_LFCC)]
    sk = ["sk_mean", "sk_std", "sk_max", "sk_p95"]
    hf = [f"hf_ratio_b{i+1}" for i in range(len(HF_BANDS_HZ))]
    cent = ["centroid_mean", "centroid_std"]
    return lfcc_mean + lfcc_std + sk + hf + cent


def extract_features_tensor(y: np.ndarray, sr: int = SR):
    """Return 50-dim torch.Tensor (float32). Lazy import — torch must be installed."""
    import torch
    return torch.from_numpy(extract_features(y, sr)).float()


def _extract_one(path: str | Path) -> np.ndarray:
    """Extract features for one path; NaN-vector on failure (so caller can mask)."""
    try:
        y, sr = load_audio(path)
        return extract_features(y, sr)
    except Exception as e:
        print(f"Error on {path}: {e}")
        return np.full(len(feature_names()), np.nan, dtype=np.float32)


def extract_features_batch(
    paths: list[str | Path],
    verbose: bool = False,
    n_jobs: int = -1,
) -> Tuple[np.ndarray, list[str]]:
    """Parallel feature extraction. Returns (X (n_samples, 50), feature_names)."""
    rows = Parallel(n_jobs=n_jobs, verbose=5 if verbose else 0)(
        delayed(_extract_one)(p) for p in paths
    )
    return np.array(rows, dtype=np.float32), feature_names()


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "00001032.wav"
    y, sr = load_audio(path)
    vec = extract_features(y, sr)
    names = feature_names()
    print(f"Audio shape       : {y.shape}  (C, N)")
    print(f"Feature vector    : {vec.shape}")
    print(f"Feature names     : {len(names)}")
    print(f"Any NaN           : {np.isnan(vec).any()}")
    print(f"First 5 values    : {vec[:5]}")
