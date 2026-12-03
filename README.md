# Pump Anomaly Detector

> Real-time acoustic anomaly detection for industrial pumps. Upload a 10-second
> WAV from a pump microphone, get a `normal` / `abnormal` verdict in under a
> second. Per-pump RandomForest classifiers trained on the MIMII dataset,
> served via FastAPI, demoable from a Streamlit dashboard, packaged as a
> two-container `docker compose up`.

**Stack:** Python · librosa · scikit-learn · FastAPI · Streamlit · Docker / Podman Quadlet · uv
**Models:** RandomForest per pump (`id_00`, `id_02`, `id_04`, `id_06`) + IsolationForest fallback
**Average F1 (abnormal class):** **0.93** across 4 pumps on a held-out test set

---

## Why this exists

Industrial pumps fail unpredictably. Bearings wear, cavitation eats impellers,
seals leak. The classical fix is scheduled maintenance — expensive and either
too early or too late. The acoustic signature of a pump shifts well before
mechanical failure becomes visible, so a microphone + a small ML model at the
edge can catch the change hours or days ahead.

This project takes the public **MIMII Sound Dataset** (10s clips of healthy
and faulty pumps) and trains one supervised classifier per pump, plus a
general-purpose IsolationForest for cold-start pumps with no fault labels yet.

---

## Architecture

```
                ┌──────────────────────┐
   pump mic ──► │  WAV (10s, 16 kHz)   │
                └──────────┬───────────┘
                           │
                           ▼
            ┌─────────────────────────────┐
            │   HPF 1 kHz + STFT          │
            │   LFCC (40) + spectral      │
            │   kurtosis (4) + HF band    │
            │   ratios (4) + centroid (2) │
            │        → 50-dim vector      │
            └──────────┬──────────────────┘
                       │
            ┌──────────▼─────────────┐         ┌────────────────────┐
            │   ModelRegistry        │ ──────► │ RF per pump_id     │
            │   (lazy-load joblib)   │         │ IsolationForest    │
            │                        │ ──────► │ general fallback   │
            └──────────┬─────────────┘         └────────────────────┘
                       │
            ┌──────────▼──────────┐
            │   FastAPI /predict  │ ──────►  JSON {label, score, threshold, ...}
            └──────────┬──────────┘
                       │
            ┌──────────▼──────────┐
            │   Streamlit demo    │
            │   waveform · mel    │
            │   spectrogram ·     │
            │   verdict · raw API │
            └─────────────────────┘
```

---

## Results

| Pump   | Model | F1 abnormal | ROC-AUC | PR-AUC | Test samples |
|--------|-------|-------------|---------|--------|--------------|
| id_00  | RF    | **0.82**    | 0.98    | 0.91   | 173          |
| id_02  | RF    | **0.94**    | 1.00    | 1.00   | 168          |
| id_04  | RF    | **1.00**    | 1.00    | 1.00   | 121          |
| id_06  | RF    | **0.97**    | 1.00    | 1.00   | 171          |
| **avg**| —     | **0.93**    | 1.00    | 0.98   | —            |

- 70/15/15 stratified split, `random_state=42`
- Tuning: `RandomizedSearchCV` `n_iter=30`, 5-fold CV, scoring = F1-abnormal
- Threshold tuned on validation set, persisted per model
- Class imbalance (~89% normal / ~11% abnormal) handled via `class_weight="balanced"`

Confusion matrices, ROC and PR curves are saved to `models/plots/` after
running `python evaluate.py`.

---

## Run locally (90 seconds)

```bash
# 1. Train (one-time, ~10 min on CPU). Skip if models/ already populated.
uv run python train_all.py

# 2. Bring up the stack.
docker compose up --build

# 3. Open the dashboard.
open http://localhost:8501

# 4. (optional) Hit the API directly.
curl -F "audio=@/path/to/clip.wav" -F "pump_id=id_00" \
     http://localhost:8000/predict
```

To enable the **"Try a sample"** tab in the dashboard, mount the dataset:

```bash
SAMPLE_DIR=/path/to/0_dbpump/pump docker compose up --build
```

---

## API

| Method | Path        | Purpose                                              |
|--------|-------------|------------------------------------------------------|
| GET    | `/health`   | Liveness + list of loaded models                     |
| GET    | `/models`   | Per-pump model name, threshold, CV-F1, test-F1       |
| POST   | `/predict`  | Multipart: `audio` (WAV) + `pump_id` form field      |

Example response from `/predict`:

```json
{
  "label":      "abnormal",
  "score":      0.873,
  "threshold":  0.25,
  "model_used": "id_00_rf",
  "pump_id":    "id_00"
}
```

Error mapping:
- `400` — empty file or unparseable WAV
- `422` — missing `audio` or `pump_id`
- `503` — registry has no models on disk
- `500` — anything else

---

## Repository layout

```
code/
├── data_loader.py          # dataset → manifest DataFrame
├── features.py             # WAV → 50-dim DSP vector (LFCC + spectral kurtosis + HF bands)
├── train.py                # one model, one pump
├── train_all.py            # all 5 models (4 supervised + 1 IsolationForest)
├── evaluate.py             # confusion matrix, ROC, PR curves → models/plots/
├── inference.py            # bytes → prediction (no FastAPI dep)
├── api/
│   ├── main.py             # POST /predict, GET /health, GET /models
│   ├── routing.py          # ModelRegistry (lazy-load + cache + disk discovery)
│   └── schemas.py          # Pydantic request/response models
├── streamlit_app/
│   └── dashboard.py        # upload | sample | metrics tabs
├── infra/docker/
│   ├── Dockerfile.api
│   └── Dockerfile.dashboard
├── docker-compose.yml
├── models/                 # joblib artifacts (gitignored)
└── tests/                  # 155 tests across phases A-D
```

---

## Design choices + trade-offs

- **Per-pump models, not one global model.** Each pump's bearings and impeller
  resonate differently. A single classifier averages those signatures and
  underperforms; per-pump RFs hold F1 ≥ 0.82 even on the noisy `id_00`.
- **LFCC over MFCC.** Pump faults live in the **1–8 kHz bearing and cavitation
  band**. The Mel scale over-resolves <1 kHz (motor fundamentals — noise) and
  under-resolves 1–8 kHz (fault signal). A linear filter bank gives uniform
  resolution exactly where the fault lives.
- **Spectral kurtosis + HF sub-band energy ratios.** Impulsive bearing-fault
  transients are kurtotic; early-stage bearing defects shift energy into the
  2.75–6.25 kHz band. These two feature families directly target the failure
  modes present in MIMII.
- **50 dims, not 660.** A smaller, hand-curated feature set generalises better
  on ~4k clips, trains in seconds, fits in <10 MB, and runs in ~50 ms per clip
  on a 1-core VPS — no GPU required.
- **IsolationForest for cold-start pumps.** When a new pump comes online with
  zero abnormal labels, the supervised model can't help. The unsupervised
  IsolationForest, trained on all healthy clips across pumps, keeps the
  service useful from day one.
- **`uv` over `pip`.** ~10× faster dependency resolution on CI; lockfile
  guarantees reproducible builds. No requirements.txt drift.
- **Multi-stage Docker.** ~280 MB runtime image vs ~1.2 GB single-stage.
- **Models mounted, not baked.** Lets you retrain without rebuilding the
  image. Bake-in is a one-line change in `Dockerfile.api` if you want a
  self-contained artifact.

---

## What's next

- [x] Automated Docker build + deploy on push to `master` (GHCR + SSH pull) — *see `.github/workflows/deploy.yml`*.
- [ ] Stream pump audio through AWS Kinesis instead of synchronous HTTP.
- [ ] Lambda inference handler + DynamoDB writes for time-series predictions.
- [ ] Bedrock alert generation: on `abnormal`, ask an LLM to draft a
      maintenance ticket with the spectrogram-anomaly bands flagged.
- [ ] CDK + Terraform stacks under `infra/` (currently scaffolded).
- [ ] Drift detection: compare today's MFCC distribution to the training
      window and re-train when KL-divergence crosses a threshold.

---

## Related docs

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — per-module deep dive, data + control flow diagrams.
- [`INTERVIEW.md`](INTERVIEW.md) — ML/DSP concepts, design rationale, anticipated Q&A.
- [`CHANGELOG.md`](CHANGELOG.md) — feature-set pivot and release history.
- [`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md) — DigitalOcean + Traefik production runbook.
- [`OPS_RUNBOOK.md`](OPS_RUNBOOK.md) — diagnostics, Tailscale edge, password rotation.

---

## Dataset

[MIMII Sound Dataset](https://zenodo.org/record/3384388) — Hitachi Ltd.
4 pump IDs, 10s clips, 16 kHz, 8-channel WAV (averaged to mono), 4,205 clips
total (~89% normal / ~11% abnormal).

## License

MIT (code). Dataset: CC BY 4.0 (see MIMII upstream).
