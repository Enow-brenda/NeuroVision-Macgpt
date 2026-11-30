# NeuroVision-SN

NeuroVision-SN is a bilingual (English/French) deep-learning dashboard built with Flask and PyTorch. It brings two models into one clean interface:

1. **Skin disease classification** — upload a skin image and receive a four-class prediction with confidence scores.
2. **Microsoft stock forecasting** — view recent adjusted-close history and a 20-business-day GRU forecast with a safe fallback.

The project was built as a master's deep-learning project and includes a reproducible Jupyter notebook for the skin classifier, local model checkpoints, a responsive web UI, and Render deployment configuration.

> **Disclaimer:** This is an educational prototype. The skin classifier is not a medical device and must not be used for diagnosis. The stock forecast is not financial advice.

## Features

- Drag-and-drop image upload with live preview
- MobileNetV3-Large skin classifier with per-class probabilities
- CPU-only inference; no GPU required
- 20-business-day Microsoft forecast chart and table
- Automatic fallback to a flat baseline when the GRU output is unrealistic or unavailable
- English/French language switching
- Health endpoint for checking model/data availability
- Responsive dashboard with no external CDN assets
- Ready-to-use Render configuration

## Project structure

```text
NeuroVision-SN/
├── backend/
│   ├── app.py                 # Flask app, models, preprocessing, and API routes
│   ├── requirements.txt       # Runtime dependencies
│   ├── Procfile               # Gunicorn start command for Heroku-style platforms
│   ├── runtime.txt            # Python 3.11 runtime
│   ├── static/
│   │   ├── css/styles.css
│   │   └── js/app.js
│   └── templates/
│       ├── base.html
│       └── index.html
├── data/
│   └── stock/                 # Runtime stock data and GRU artifacts
│       ├── MSFT_daily.csv
│       ├── gru_msft_20day.pt
│       ├── gru_metrics.csv
│       └── msft_20day_forecast.csv
├── dataset/
│   └── CNN_Skin_Disease/
│       └── Dataset_Gabungan/
│           ├── Chickenpox/
│           ├── Measles/
│           ├── Monkeypox/
│           └── Normal/
├── models/
│   └── skin_model.pt          # Deployed MobileNetV3 skin checkpoint
├── notebooks/
│   └── CNN_skin_classification.ipynb
└── render.yaml
```

The scratch `my_notebooks/` workflow is intentionally not part of this repository. The files needed by the running app have been promoted to `data/stock/`.

## Quick start

### 1. Clone the repository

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

### 4. Run the app

```bash
python backend/app.py
```

Open <http://localhost:5000>. Set `PORT` to use a different port, or `FLASK_DEBUG=1` for local debug mode.

## Models and training

### Skin disease classifier

`notebooks/CNN_skin_classification.ipynb` documents the full workflow:

- Audited **1,429 raw images** across `Chickenpox`, `Measles`, `Monkeypox`, and `Normal`
- Removed exact duplicates and grouped near-duplicates with perceptual hashing, leaving **775 unique photo groups**
- Built a leakage-safe split with `StratifiedGroupKFold`: **545 train / 116 validation / 114 test**
- Compared a scratch CNN against MobileNetV3-Large, EfficientNet-B0, DenseNet121, and ResNet18
- Selected MobileNetV3-Large as the deployed model

Selected validation results:

| Model | Accuracy | Macro F1 | ROC-AUC |
|---|---:|---:|---:|
| Scratch CNN | 0.586 | 0.539 | 0.811 |
| MobileNetV3-Large (selected) | 0.905 | 0.880 | 0.975 |
| MobileNetV3 fine-tuned (not selected) | 0.897 | 0.876 | 0.977 |

The deployed checkpoint uses 224×224 inputs, ImageNet normalization, a replaced `Linear(1280 -> 4)` classifier head, and approximately 4.2 million parameters. The API reports the architecture and checkpoint metadata with every prediction.

### Microsoft stock forecast

The stock model is a direct multi-output GRU:

- Two GRU layers, hidden size 32, dropout 0.2
- 20-day adjusted-close lookback
- Linear head producing 20 future values
- Chronological 70/15/15 train/validation/test split with train-only scaling

The saved GRU has a test RMSE of about **462.70**, compared with about **28.44** for a persistence baseline. For that reason, the app checks every forecast and falls back to the last observed price when predictions are invalid or unreliable. The response `source` field indicates whether the result came from `gru_model`, `saved_output`, or `baseline_fallback`. Future dates are weekdays; exchange holidays are not modeled.

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Render the dashboard |
| `GET` | `/api/health` | Report skin checkpoint, stock CSV, and GRU checkpoint availability |
| `POST` | `/api/predict` | Upload an image using the `image` form field |
| `GET` | `/api/forecast` | Return history and 20 forecast points |
| `GET` | `/set_language/<en|fr>?next=/` | Switch the interface language |

Example prediction response:

```json
{
  "class": "Normal",
  "confidence": 0.9821,
  "probabilities": {
    "Chickenpox": 0.0031,
    "Measles": 0.0012,
    "Monkeypox": 0.0136,
    "Normal": 0.9821
  },
  "model": "skin_model.pt",
  "arch": "mobilenet_v3",
  "val_f1": null,
  "filename": "example.jpg"
}
```

Uploads are limited to PNG, JPG, JPEG, or WEBP files up to 8 MB.

## Deployment

`render.yaml` defines a Render web service named `neurovision`:

- `rootDir: backend`
- Build: `pip install -r requirements.txt`
- Start: `gunicorn --bind 0.0.0.0:$PORT app:app`
- Python 3.11
- Render-generated `SECRET_KEY`

Because `backend/app.py` resolves paths relative to the repository root, keep `backend/`, `data/`, and `models/` together at the same level when deploying.

Set `SECRET_KEY` explicitly outside local development. Only load trusted checkpoint files: inference uses `torch.load(..., weights_only=False)`.

## Troubleshooting

- **Prediction returns 503** — confirm `models/skin_model.pt` exists and start the app from the repository root or via `python backend/app.py`.
- **Forecast panel shows a flat line** — check `/api/health`; the app may be using `baseline_fallback` because the GRU output failed its sanity check.
- **French/English text does not switch** — ensure session cookies are enabled; language is stored in the Flask session.
