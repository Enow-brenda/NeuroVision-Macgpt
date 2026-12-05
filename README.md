# NeuroVision-SN

NeuroVision-SN is a bilingual (English/French) deep-learning demo built with **Streamlit** and **PyTorch**. It brings two models into one clean interface:

- **Skin Analysis (CNN)** - upload a skin image and get a predicted class, confidence score, and per-class probabilities.
- **Market Forecast (GRU)** - 20-business-day MSFT close-price forecast using a 60-day lookback and live `yfinance` data (with offline fallback bundled in the model).

> Educational demo only. The skin classifier is not a medical device, and the stock forecast is not financial advice.

## Features

- Polished Streamlit UI (hero header, sidebar model status, segmented tabs, styled metrics/cards)
- Skin prediction panel with image preview, confidence bar, and class-probability breakdown
- Stock forecast panel with key metrics, actual-vs-forecast chart, and forecast table
- English/French language toggle
- Live MSFT data via `yfinance` with offline fallback (`models/gru_stock_model.pt` embedded data or `STOCK_FALLBACK_CSV`)

## Project Layout

```text
NeuroVision-SN/
|-- .streamlit/
|   |-- config.toml            # Streamlit theme
|-- backend/
|   |-- app.py                 # Streamlit app, model loading, inference, forecast
|   |-- requirements.txt       # Python dependencies
|-- models/
|   |-- skin_model.pt          # Skin classifier checkpoint
|   |-- gru_stock_model.pt     # MSFT GRU return-forecast model (with offline fallback data)
|-- notebooks/
|   |-- Microsoft_GRU_Timeseries_fixed.ipynb
|   |-- clean_fixed.ipynb
|-- Dockerfile
|-- streamlit_app.py           # Root Streamlit entrypoint
|-- requirements.txt           # Root deps (for Streamlit Cloud)
```

## Models

### Skin classifier (CNN)

- Input: RGB image (resized to model `img_size`, ImageNet normalization by default)
- Output: 4 classes (`Acne`, `Eczema`, `Healthy skin`, `Psoriasis`)
- Checkpoint metadata: `arch`, `classes`, `img_size`, `mean`, `std`, `model_state`

### Stock forecast (GRU)

- Ticker: `MSFT`
- Task: direct 20-business-day **close return** forecast (reconstructed to prices)
- Lookback: 60 days
- Input features: `Open`, `High`, `Low`, `Volume`, `Close`
- Model: 2-layer GRU (`64 -> 32`) + dense head, trained in `notebooks/Microsoft_GRU_Timeseries_fixed.ipynb`
- Inference: fetches recent MSFT OHLCV via `yfinance`; if unavailable, uses offline fallback data embedded in `models/gru_stock_model.pt` (or `STOCK_FALLBACK_CSV`).

## Run Locally

```powershell
cd "D:\Masters stuff\deep learning\NeuroVision-SN"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run backend/app.py
```

Open the local URL shown by Streamlit (usually <http://localhost:8501>). You can also run `streamlit run streamlit_app.py`.

Environment overrides:

- `STOCK_MODEL_PATH` - path to the GRU `.pt` model
- `STOCK_FALLBACK_CSV` - optional offline MSFT OHLCV CSV fallback
- `SKIN_MODEL_PATH` - path to the skin classifier `.pt`

## Docker

```powershell
docker build -t neurovision-sn .
docker run --rm -p 8501:8501 neurovision-sn
```

Open <http://localhost:8501>.

## Deploy (recommended: Streamlit Community Cloud)

1. Push this repo to GitHub (public repo is easiest for free Community Cloud).
2. In Streamlit Community Cloud, create a new app from the repo.
3. Set **Main file path** to `backend/app.py` (or `streamlit_app.py`).
4. Deploy.

Notes:
- The app uses CPU PyTorch; first boot can be slow while dependencies/models load.
- Live forecast needs outbound access to Yahoo Finance (`yfinance`); if blocked, the app falls back to the bundled offline data.
- Other options: Hugging Face Spaces (Docker), Render/Fly.io (container). Keep secrets out of the repo.

## Retraining / Updating

- Stock model: run `notebooks/Microsoft_GRU_Timeseries_fixed.ipynb` (it exports `models/gru_stock_model.pt`).
- Skin model: run `notebooks/clean_fixed.ipynb` (or your training notebook) and export a compatible checkpoint to `models/skin_model.pt`.

## Notes

- Keep raw/large datasets out of Git when possible (`data/` is gitignored by default).
- The Streamlit app loads models directly from `models/` and forecasts from live market data at runtime.
