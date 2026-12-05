# NeuroVision-SN

NeuroVision-SN is a bilingual (English/French) deep-learning dashboard built with Flask and PyTorch. It brings two models into one clean interface:

1. **Skin disease classification** - upload a skin image and get a prediction with class probabilities.
2. **Microsoft stock forecasting** - view recent MSFT prices and a 20-business-day GRU forecast.

Built as a master's deep-learning project with reproducible notebooks, local PyTorch checkpoints, and a responsive web UI.

> **Disclaimer:** Educational prototype only. The skin classifier is not a medical device. The stock forecast is not financial advice.

## Features

- Drag-and-drop skin image upload with preview
- Checkpoint-driven CNN classifier (class names / image size / normalization loaded from checkpoint metadata)
- CPU-only inference (no GPU required)
- 20-business-day Microsoft forecast chart + table
- GRU forecast runs directly from the saved model: uses live `yfinance` data when available, with an offline fallback embedded in the model
- English/French language switch
- `/api/health` status endpoint
- Responsive dashboard (no external CDN assets)

## Project structure

```text
NeuroVision-SN/
├── backend/
│   ├── app.py                 # Flask app, model loading, inference, forecast API
│   ├── requirements.txt
│   ├── Procfile
│   ├── runtime.txt
│   ├── static/
│   │   ├── css/styles.css
│   │   └── js/app.js
│   └── templates/
│       ├── base.html
│       └── index.html
├── dataset/
│   └── CNN_Skin_Disease/Dataset_Gabungan/{Chickenpox,Measles,Monkeypox,Normal}/
├── models/
│   ├── skin_model.pt          # Skin classifier checkpoint
│   └── gru_stock_model.pt     # Return-based GRU stock model (used by frontend)
├── notebooks/
│   ├── CNN_skin_classification.ipynb
│   └── Microsoft_GRU_Timeseries_fixed.ipynb
└── README.md
```

## Quick start

### 1. Clone

```bash
git clone https://github.com/Enow-brenda/NeuroVision-Macgpt.git
cd NeuroVision-Macgpt
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. Run

```bash
python backend/app.py
```

Open <http://localhost:5000> (`PORT` and `FLASK_DEBUG=1` supported).

## Models

### Skin disease classifier

`notebooks/CNN_skin_classification.ipynb` documents the workflow:
- Audited 1,429 raw images across `Chickenpox`, `Measles`, `Monkeypox`, `Normal`
- Removed exact/near-duplicate images (perceptual hashing) and used a leakage-safe grouped split
- Compared scratch and transfer models; deployed the selected transfer CNN checkpoint

The Flask app loads `models/skin_model.pt` from checkpoint metadata (`arch`, `classes`, `img_size`, `mean`, `std`), so compatible checkpoints can be swapped without code changes.

### Microsoft stock forecast (GRU)

`notebooks/Microsoft_GRU_Timeseries_fixed.ipynb` trains the stock model:
- Input: 60-day lookback window of OHLCV percentage returns
- Model: 2-layer GRU (`64 -> 32`) + dense head, direct 20-day output
- Target: next 20 daily Close returns (reconstructed to prices for evaluation/forecast)
- Split: chronological train/validation/test (no shuffle), scalers fit on training data only
- Evaluation: compared against a persistence baseline (daily MSFT is near random-walk, so beating baseline is not guaranteed)

The backend loads `models/gru_stock_model.pt` and forecasts directly:
- **Live mode:** downloads recent MSFT OHLCV with `yfinance`, then predicts the next 20 business days.
- **Offline fallback:** uses recent fallback data embedded in the model (or `data/stock/MSFT_daily.csv` if present) when live data is unavailable.

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Dashboard |
| `GET` | `/api/health` | Model availability/status |
| `POST` | `/api/predict` | Skin prediction (`image` form field) |
| `GET` | `/api/forecast` | 20-day stock forecast + recent history |
| `GET` | `/set_language/<en|fr>?next=/` | Switch language |

Example prediction response:

```json
{
  "class": "Normal",
  "confidence": 0.98,
  "probabilities": {"Chickenpox": 0.01, "Measles": 0.0, "Monkeypox": 0.01, "Normal": 0.98},
  "model": "skin_model.pt",
  "arch": "densenet121"
}
```

Uploads: PNG/JPG/JPEG/WEBP, max 8 MB.

## Deployment options (no-slow-load)

Render free web services sleep after inactivity (cold start). Better options for this app:

| Option | Why use it | Notes |
|---|---|---|
| **Hugging Face Spaces (Docker)** | Simple for ML demos, supports Flask/Docker | Free tier can sleep; easy Git push deploy |
| **Fly.io** | Fast container deploy, can keep 1 machine running | Small always-on VM avoids cold starts (paid small VM) |
| **Koyeb** | Simple container/web deploy | Free tier available; check sleep/limits |
| **Google Cloud Run** | Fast, scalable, HTTPS by default | Scales to zero by default (cold start); set min instances=1 to stay warm (cost) |
| **Railway** | Very easy GitHub deploy | Usually paid after trial/credits |
| **Small VPS (Hetzner/DO) + Docker/Nginx** | Always on, predictable, no cold starts | Best if you want it always fast; ~$4-7/mo |

Recommended for a class/demo: **Hugging Face Spaces (Docker)** for easiest free hosting, or a **small Fly.io/VPS always-on** if you want no cold start.

### Docker quick deploy (works on most platforms)

Create a `Dockerfile` (if your platform needs one) with a Python 3.11 image, install `backend/requirements.txt`, copy the repo, and run:

```bash
gunicorn --bind 0.0.0.0:$PORT --chdir backend app:app
```

Set `SECRET_KEY` in production. Only load trusted model checkpoints (`torch.load(..., weights_only=False)` is used).

## Troubleshooting

- **`/api/predict` 503** - ensure `models/skin_model.pt` exists.
- **Forecast unavailable/offline** - app will use embedded fallback data when live `yfinance` data can't be fetched; check `/api/health` and server logs.
- **Language not switching** - enable session cookies.
