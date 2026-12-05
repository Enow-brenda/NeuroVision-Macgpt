from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "stock"
STOCK_MODEL_PATH = Path(os.environ.get("STOCK_MODEL_PATH", str(MODELS_DIR / "gru_stock_model.pt")))
STOCK_FALLBACK_CSV = Path(os.environ.get("STOCK_FALLBACK_CSV", str(DATA_DIR / "MSFT_daily.csv")))
SKIN_MODEL_PATH = Path(os.environ.get("SKIN_MODEL_PATH", str(MODELS_DIR / "skin_model.pt")))
DEVICE = torch.device("cpu")
STOCK_TICKER = "MSFT"

TEXT = {
    "en": {
        "eyebrow": "AI-powered health & market intelligence",
        "title": "NeuroVision",
        "subtitle": "A calm workspace for two deep-learning models.",
        "lead": "Upload a skin image for an instant CNN prediction, or generate a 20-day Microsoft price outlook with a GRU time-series model.",
        "skin_tab": "Skin Analysis",
        "stock_tab": "Market Forecast",
        "skin_header": "Skin disease classifier",
        "skin_sub": "Upload a clear photo of the skin area. The model returns the most likely class and confidence scores.",
        "upload": "Drop a skin image here",
        "predict": "Analyze image",
        "result": "Top prediction",
        "confidence": "Confidence",
        "probs": "Class probabilities",
        "no_image": "Upload an image to see the prediction.",
        "stock_header": "Microsoft 20-day forecast",
        "stock_sub": "A GRU model forecasts the next 20 business days from the latest 60-day market window.",
        "run_forecast": "Refresh forecast",
        "last_close": "Last close",
        "next_day": "Next business day",
        "horizon": "20-day outlook",
        "rmse": "Test RMSE (GRU / baseline)",
        "source": "Source",
        "chart": "Price history & forecast",
        "table": "Forecast details",
        "warn_offline": "Live market data unavailable - showing an offline forecast from data bundled with the model.",
        "warn_flat": "Model output looked unrealistic; showing a conservative flat baseline instead.",
        "model_missing": "Model file not found.",
        "disclaimer_skin": "Educational demo only - not a medical device. Consult a professional for diagnosis.",
        "disclaimer_stock": "Not financial advice. Forecasts are model estimates and may be wrong.",
        "about": "About",
        "about_skin": "CNN image classifier trained on labeled skin-condition images. Outputs class probabilities (softmax).",
        "about_stock": "2-layer GRU trained on MSFT OHLCV returns (60-day lookback, 20-day horizon). Uses live Yahoo Finance data when available.",
        "classes": "Classes",
        "arch": "Architecture",
        "ready": "Ready",
        "missing": "Missing",
        "input": "Input image",
        "result_label": "Analysis result",
        "drop_hint": "Drop an image to begin",
        "drop_types": "PNG, JPG or WEBP  -  clear, well-lit photo works best",
        "ready_hint": "Image ready. Click Analyze image to run the model.",
        "models": "Models",
        "note": "Predictions are for demonstration/education only.",
        "skin_kicker": "Computer vision",
        "stock_kicker": "Time-series forecasting",
        "how_it_works": "How to use",
        "skin_step1": "Upload a skin photo",
        "skin_step2": "Run the CNN analysis",
        "skin_step3": "Review probabilities",
        "model_info": "Model info",
        "preview": "Preview",
        "no_preview": "No image selected yet",
        "analyzed": "Analysis complete",
        "top_match": "Most likely condition",
        "all_classes": "All class scores",
        "awaiting": "Awaiting image",
        "forecast_kicker": "Market model",
        "live_data": "Live MSFT data when available; offline fallback when not.",
        "ticker": "Ticker",
        "window": "Lookback",
        "horizon_label": "Horizon",
        "conf_high": "High confidence",
        "conf_mid": "Moderate confidence",
        "conf_low": "Low confidence",
        "image_ready_title": "Image ready",
        "image_ready_body": "Click Analyze image to get class probabilities for {n} conditions.",
        "tip": "Tip: use a close, well-lit image of the affected skin area.",
        "running": "Running forecast...",
        "failed": "Forecast failed",
        "data": "Data",
    },
    "fr": {
        "eyebrow": "Intelligence sante & marche par IA",
        "title": "NeuroVision",
        "subtitle": "Un espace clair pour deux modeles de deep learning.",
        "lead": "Deposez une image cutanee pour une prediction CNN instantanee, ou genere une projection Microsoft sur 20 jours avec un modele GRU.",
        "skin_tab": "Analyse cutanee",
        "stock_tab": "Prevision marche",
        "skin_header": "Classificateur de maladies cutanees",
        "skin_sub": "Deposez une photo nette de la zone. Le modele renvoie la classe la plus probable et les scores de confiance.",
        "upload": "Deposez une image ici",
        "predict": "Analyser l'image",
        "result": "Prediction principale",
        "confidence": "Confiance",
        "probs": "Probabilites par classe",
        "no_image": "Deposez une image pour voir la prediction.",
        "stock_header": "Prevision Microsoft sur 20 jours",
        "stock_sub": "Un modele GRU prevoit les 20 prochains jours ouvres a partir des 60 derniers jours de marche.",
        "run_forecast": "Actualiser la prevision",
        "last_close": "Dernier cours",
        "next_day": "Prochain jour ouvre",
        "horizon": "Perspective 20 jours",
        "rmse": "RMSE test (GRU / baseline)",
        "source": "Source",
        "chart": "Historique et prevision",
        "table": "Details de la prevision",
        "warn_offline": "Donnees de marche en direct indisponibles - affichage d'une prevision hors ligne embarquee dans le modele.",
        "warn_flat": "Sortie du modele irrealiste ; affichage d'une baseline prudente constante.",
        "model_missing": "Fichier modele introuvable.",
        "disclaimer_skin": "Demo educative uniquement - pas un dispositif medical. Consultez un professionnel pour un diagnostic.",
        "disclaimer_stock": "Pas un conseil financier. Les previsions sont des estimations et peuvent etre fausses.",
        "about": "A propos",
        "about_skin": "Classificateur CNN entraine sur des images annotees. Sort des probabilites par classe (softmax).",
        "about_stock": "GRU a 2 couches entraine sur les rendements MSFT OHLCV (fenetre 60 jours, horizon 20 jours). Utilise Yahoo Finance en direct si disponible.",
        "classes": "Classes",
        "arch": "Architecture",
        "ready": "Pret",
        "missing": "Manquant",
        "input": "Image d'entree",
        "result_label": "Resultat de l'analyse",
        "drop_hint": "Deposez une image pour commencer",
        "drop_types": "PNG, JPG ou WEBP  -  photo nette et bien eclairee recommandee",
        "ready_hint": "Image prete. Cliquez sur Analyser l'image pour lancer le modele.",
        "models": "Modeles",
        "note": "Predictions a but demonstratif/educatif uniquement.",
        "skin_kicker": "Vision par ordinateur",
        "stock_kicker": "Prevision de series temporelles",
        "how_it_works": "Comment utiliser",
        "skin_step1": "Deposez une photo",
        "skin_step2": "Lancez l'analyse CNN",
        "skin_step3": "Consultez les probabilites",
        "model_info": "Infos modele",
        "preview": "Apercu",
        "no_preview": "Aucune image selectionnee",
        "analyzed": "Analyse terminee",
        "top_match": "Condition la plus probable",
        "all_classes": "Scores par classe",
        "awaiting": "En attente d'image",
        "forecast_kicker": "Modele de marche",
        "live_data": "Donnees MSFT en direct si disponibles ; repli hors ligne sinon.",
        "ticker": "Ticker",
        "window": "Fenetre",
        "horizon_label": "Horizon",
        "conf_high": "Confiance elevee",
        "conf_mid": "Confiance moderee",
        "conf_low": "Confiance faible",
        "image_ready_title": "Image prete",
        "image_ready_body": "Cliquez sur Analyser l'image pour obtenir les probabilites de {n} conditions.",
        "tip": "Astuce : utilisez une image proche et bien eclairee de la zone touchee.",
        "running": "Prevision en cours...",
        "failed": "Echec de la prevision",
        "data": "Donnees",
    },
}


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class SkinScratchCNN(nn.Module):
    def __init__(self, dropout: float = 0.3, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


class StockGRU(nn.Module):
    def __init__(self, input_size=5, hidden_size1=64, hidden_size2=32, horizon=20, dropout=0.2):
        super().__init__()
        self.gru1 = nn.GRU(input_size=input_size, hidden_size=hidden_size1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.gru2 = nn.GRU(input_size=hidden_size1, hidden_size=hidden_size2, batch_first=True)
        self.fc = nn.Linear(hidden_size2, horizon)

    def forward(self, x):
        output, _ = self.gru1(x)
        output = self.dropout(output)
        output, _ = self.gru2(output)
        last_output = output[:, -1, :]
        return self.fc(last_output).unsqueeze(-1)


ARCH_ALIASES = {
    "mobilenet_v3_large": "mobilenet_v3", "mobilenetv3": "mobilenet_v3", "mobilenet_v3": "mobilenet_v3",
    "mobilenet_v2": "mobilenet_v2", "mobilenetv2": "mobilenet_v2", "resnet18": "resnet18",
    "densenet121": "densenet121", "efficientnet_b0": "efficientnet_b0", "efficientnet-b0": "efficientnet_b0",
    "scratch_cnn": "SkinScratchCNN", "skinscratchcnn": "SkinScratchCNN",
}


def normalize_arch(arch: str | None) -> str:
    if not arch:
        return "SkinScratchCNN"
    return ARCH_ALIASES.get(str(arch).strip().lower(), str(arch))


def infer_arch_from_state(state_dict: dict) -> str | None:
    keys = list(state_dict.keys())
    if not keys:
        return None
    if any(k.startswith("features.denseblock") for k in keys):
        return "densenet121"
    if any(k.startswith("features.0.0") or k == "classifier.3.weight" for k in keys) and any("features.0.0" in k for k in keys):
        return "mobilenet_v3"
    if any(k.startswith("layer1.") for k in keys) and "fc.weight" in keys:
        return "resnet18"
    if any(k.startswith("features.0.0") for k in keys) and "classifier.1.weight" in keys:
        return "mobilenet_v2"
    if any(k.startswith("head.") for k in keys) and any(k.startswith("features.") for k in keys):
        return "SkinScratchCNN"
    return None


def format_arch_name(arch: str | None) -> str:
    names = {"densenet121": "DenseNet121", "mobilenet_v3": "MobileNetV3-Large", "mobilenet_v2": "MobileNetV2",
             "resnet18": "ResNet18", "efficientnet_b0": "EfficientNet-B0", "SkinScratchCNN": "Scratch CNN"}
    normalized = normalize_arch(arch)
    return names.get(normalized, str(arch or "Unknown model"))


def build_skin_model(checkpoint, num_classes):
    state_dict = checkpoint["model_state"]
    arch = normalize_arch(checkpoint.get("arch") or infer_arch_from_state(state_dict))
    dropout = float(checkpoint.get("dropout", 0.3))
    if arch == "SkinScratchCNN":
        model = SkinScratchCNN(dropout=dropout, num_classes=num_classes)
    elif arch == "mobilenet_v3":
        base = models.mobilenet_v3_large(weights=None)
        base.classifier[3] = nn.Linear(base.classifier[3].in_features, num_classes)
        model = base
    elif arch == "mobilenet_v2":
        base = models.mobilenet_v2(weights=None)
        in_features = base.classifier[1].in_features
        base.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
        model = base
    elif arch == "resnet18":
        base = models.resnet18(weights=None)
        in_features = base.fc.in_features
        base.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
        model = base
    elif arch == "densenet121":
        base = models.densenet121(weights=None)
        base.classifier = nn.Linear(base.classifier.in_features, num_classes)
        model = base
    elif arch == "efficientnet_b0":
        base = models.efficientnet_b0(weights=None)
        base.classifier[1] = nn.Linear(base.classifier[1].in_features, num_classes)
        model = base
    else:
        raise ValueError(f"Unsupported skin checkpoint architecture: {arch}")
    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()
    return model, arch


@st.cache_resource(show_spinner=False)
def load_skin_bundle():
    if not SKIN_MODEL_PATH.exists():
        return None
    checkpoint = torch.load(SKIN_MODEL_PATH, map_location=DEVICE, weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint and "model_state" not in checkpoint:
        checkpoint = {**checkpoint, "model_state": checkpoint["state_dict"]}
    if isinstance(checkpoint, dict) and "model_state" not in checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        checkpoint = {"model_state": checkpoint}
    state_dict = checkpoint.get("model_state")
    classes = checkpoint.get("classes") or checkpoint.get("class_names") or checkpoint.get("labels")
    if not isinstance(state_dict, dict) or not classes:
        return None
    classes = [str(n) for n in classes]
    arch = normalize_arch(checkpoint.get("arch") or checkpoint.get("model") or infer_arch_from_state(state_dict))
    size = int(checkpoint.get("img_size") or checkpoint.get("image_size") or 224)
    mean = [float(v) for v in checkpoint.get("mean", [0.485, 0.456, 0.406])]
    std = [float(v) for v in checkpoint.get("std", [0.229, 0.224, 0.225])]
    model, resolved_arch = build_skin_model({**checkpoint, "arch": arch, "model_state": state_dict}, len(classes))
    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return {"model": model, "transform": transform, "classes": classes, "arch_label": format_arch_name(resolved_arch),
            "val_f1": checkpoint.get("best_val_f1") or checkpoint.get("val_f1")}


@st.cache_resource(show_spinner=False)
def load_stock_bundle():
    if not STOCK_MODEL_PATH.exists():
        return None
    checkpoint = torch.load(STOCK_MODEL_PATH, map_location=DEVICE, weights_only=False)
    model = StockGRU(
        input_size=int(checkpoint.get("input_dim", 5)),
        hidden_size1=int(checkpoint.get("hidden_size1", 64)),
        hidden_size2=int(checkpoint.get("hidden_size2", 32)),
        horizon=int(checkpoint.get("horizon", 20)),
        dropout=float(checkpoint.get("dropout", 0.2)),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(DEVICE).eval()
    return {
        "model": model,
        "lookback": int(checkpoint.get("lookback", 60)),
        "horizon": int(checkpoint.get("horizon", 20)),
        "input_features": checkpoint.get("input_features", ["Open", "High", "Low", "Volume", "Close"]),
        "x_mean": np.array(checkpoint["x_scaler_mean"], dtype=np.float32),
        "x_scale": np.array(checkpoint["x_scaler_scale"], dtype=np.float32),
        "y_mean": np.array(checkpoint["y_scaler_mean"], dtype=np.float32),
        "y_scale": np.array(checkpoint["y_scaler_scale"], dtype=np.float32),
        "rmse": checkpoint.get("test_rmse"),
        "baseline_rmse": checkpoint.get("baseline_rmse"),
        "fallback_recent_data": checkpoint.get("fallback_recent_data"),
    }


def predict_skin(bundle, image: Image.Image):
    tensor = bundle["transform"](image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(bundle["model"](tensor), dim=1)[0].detach().cpu().numpy()
    idx = int(np.argmax(probs))
    return bundle["classes"][idx], float(probs[idx]), {name: float(p) for name, p in zip(bundle["classes"], probs)}


def future_business_dates(last_date, count):
    dates = []
    cursor = pd.Timestamp(last_date)
    while len(dates) < count:
        cursor += pd.Timedelta(days=1)
        if cursor.weekday() < 5:
            dates.append(cursor)
    return dates


def valid_prices(values, last_price):
    arr = np.asarray(values, dtype=float)
    return bool(np.isfinite(arr).all() and (arr > 0).all() and (arr < last_price * 4).all())


def fetch_recent_stock_data(ticker: str, lookback_days: int = 120) -> pd.DataFrame:
    import yfinance as yf
    period_days = max(lookback_days * 3, 260)
    end = pd.Timestamp.utcnow().normalize()
    start = end - pd.Timedelta(days=period_days)
    data = yf.download(ticker, start=start.strftime("%Y-%m-%d"), progress=False, auto_adjust=False)
    if data is None or data.empty:
        raise ValueError(f"No live data returned for {ticker}.")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.reset_index()
    data.columns = [str(c).lower().replace(" ", "_") for c in data.columns]
    if "date" not in data.columns:
        data = data.rename(columns={data.columns[0]: "date"})
    return data


def load_fallback_stock_data(bundle: dict | None = None) -> pd.DataFrame:
    if bundle and bundle.get("fallback_recent_data"):
        data = pd.DataFrame(bundle["fallback_recent_data"])
        data.columns = [str(c).lower().replace(" ", "_") for c in data.columns]
        if "date" in data.columns:
            data["date"] = pd.to_datetime(data["date"])
        return data
    if STOCK_FALLBACK_CSV.exists():
        data = pd.read_csv(STOCK_FALLBACK_CSV)
        data.columns = [str(c).lower().replace(" ", "_") for c in data.columns]
        return data
    raise FileNotFoundError("No stock data available (live fetch failed and no offline fallback).")


def forecast_stock(bundle):
    features = bundle["input_features"]
    lookback = int(bundle["lookback"])
    horizon = int(bundle["horizon"])
    warning = None
    try:
        frame = fetch_recent_stock_data(STOCK_TICKER, lookback_days=lookback + 40)
        data_source = "live (yfinance)"
    except Exception:
        frame = load_fallback_stock_data(bundle)
        data_source = "offline fallback"
        warning = "offline"

    missing = [f for f in features if f.lower() not in frame.columns]
    if missing:
        raise ValueError(f"Stock data missing columns: {missing}")

    raw = frame[["date"] + [f.lower() for f in features]].dropna().copy()
    if len(raw) < lookback + 2:
        raise ValueError("Not enough market data to build a forecast window.")

    close_col = "close" if "close" in raw.columns else features[-1].lower()
    actual_values = raw[close_col].astype(float).to_numpy()
    actual_dates = pd.to_datetime(raw["date"])
    last_price = float(actual_values[-1])

    returns = raw[[f.lower() for f in features]].astype(float).pct_change().dropna().to_numpy()
    if len(returns) < lookback:
        raise ValueError("Not enough return history to build a forecast window.")
    window = returns[-lookback:]
    x_scaled = (window - bundle["x_mean"]) / (bundle["x_scale"] + 1e-8)
    inputs = torch.tensor(x_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred_scaled = bundle["model"](inputs).cpu().numpy().reshape(-1, 1)

    pred_returns = (pred_scaled[:, 0] * (bundle["y_scale"][0] + 1e-8)) + bundle["y_mean"][0]
    pred_returns = np.clip(pred_returns, -0.2, 0.2)
    forecast_values = last_price * np.cumprod(1 + pred_returns[:horizon])

    source = "GRU model"
    if not valid_prices(forecast_values, last_price):
        warning = "flat"
        forecast_values = np.full(horizon, last_price, dtype=float)
        source = "flat baseline"

    forecast_dates = future_business_dates(actual_dates.iloc[-1], horizon)
    hist_n = min(60, len(actual_values))
    history_df = pd.DataFrame({"Date": actual_dates.iloc[-hist_n:].values, "Close": actual_values[-hist_n:]})
    forecast_df = pd.DataFrame({"Date": forecast_dates, "Predicted_Close": forecast_values})
    return {
        "history": history_df, "forecast": forecast_df, "last_price": last_price,
        "next_price": float(forecast_values[0]), "horizon_price": float(forecast_values[-1]),
        "rmse": bundle.get("rmse"), "baseline_rmse": bundle.get("baseline_rmse"),
        "source": source, "data_source": data_source, "warning": warning,
    }


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --ink: #1F1B2E;
  --ink-2: #4B4563;
  --muted: #6F6A84;
  --line: #E8E3F3;
  --line-2: #DDD6EE;
  --brand: #7C3AED;
  --brand-d: #6D28D9;
  --brand-dd: #4C1D95;
  --brand-l: #F3F0FF;
  --ok: #059669;
  --warn: #D97706;
  --bad: #DC2626;
}

html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
.stApp {
  background:
    radial-gradient(900px 500px at 8% -10%, rgba(124,58,237,0.15), transparent 60%),
    radial-gradient(700px 420px at 92% 0%, rgba(99,102,241,0.10), transparent 55%),
    linear-gradient(180deg, #F8F7FC 0%, #F3F1F9 100%);
}
.block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1280px; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

/* ---------- Hero ---------- */
.hero { position: relative; padding: 2.1rem 2.4rem; border-radius: 28px; border: 1px solid rgba(124,58,237,0.13);
  background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(249,246,255,0.97) 55%, rgba(244,246,255,0.95) 100%);
  box-shadow: 0 18px 55px rgba(79,42,160,0.09), 0 2px 6px rgba(0,0,0,0.02); margin-bottom: 1.1rem; overflow: hidden; }
.hero:before { content:""; position:absolute; top:-120px; right:-60px; width:340px; height:340px;
  background: radial-gradient(circle at 35% 35%, #D8CCFF 0%, #8B5CF6 38%, transparent 72%); opacity:0.30; filter: blur(8px); pointer-events:none; }
.hero .eyebrow { display:inline-flex; align-items:center; gap:8px; font-size:0.74rem; font-weight:800; letter-spacing:0.12em;
  text-transform:uppercase; color: var(--brand); margin-bottom:0.65rem; position:relative; }
.hero .eyebrow .dot { width:7px; height:7px; background: var(--brand); border-radius:50%; box-shadow:0 0 0 4px rgba(124,58,237,0.14); display:inline-block; }
.hero h1 { margin:0 0 0.35rem 0; font-size:2.7rem; line-height:1.05; letter-spacing:-0.04em; color: var(--ink); font-weight:800; position:relative; }
.hero h1 span { color: var(--brand); }
.hero .sub { font-size:1.04rem; color: var(--ink-2); font-weight:600; margin-bottom:0.55rem; position:relative; }
.hero p { margin:0; color: var(--muted); font-size:0.98rem; line-height:1.75; max-width:760px; position:relative; }
.pills { margin-top:1.1rem; display:flex; gap:10px; flex-wrap:wrap; position:relative; }
.pill { padding:7px 14px; border-radius:999px; font-size:0.74rem; font-weight:700; background:#fff; border:1px solid #E6E1F5; color:#5B4B8A; box-shadow:0 1px 2px rgba(0,0,0,0.03); }
.pill.accent { background: var(--brand-l); color: var(--brand-d); border-color:#DDD6FE; }

/* ---------- Tabs ---------- */
.stTabs { margin-top: 0.4rem; }
.stTabs [data-baseweb="tab-list"],
.stTabs [role="tablist"] {
  display: flex !important;
  gap: 10px !important;
  column-gap: 10px !important;
  padding: 10px !important;
  margin: 0 0 1.5rem 0 !important;
  width: 100% !important;
  box-sizing: border-box !important;
  background: #EFEBF7 !important;
  border: 1px solid #E2DBF1 !important;
  border-radius: 20px !important;
  box-shadow: none !important;
}
.stTabs button[role="tab"],
.stTabs [data-baseweb="tab"] {
  flex: 1 1 0 !important;
  box-sizing: border-box !important;
  min-height: 56px !important;
  height: 56px !important;
  padding-left: 36px !important;
  padding-right: 36px !important;
  padding-top: 0 !important;
  padding-bottom: 0 !important;
  margin: 0 !important;
  border-radius: 14px !important;
  background: transparent !important;
  border: 1px solid transparent !important;
  color: #6B6580 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  transition: background .18s ease, color .18s ease, box-shadow .18s ease;
}
/* inner text wrapper: guarantees horizontal breathing room even if the button padding is overridden */
.stTabs button[role="tab"] > div,
.stTabs button[role="tab"] [data-testid="stMarkdownContainer"] {
  padding-left: 12px !important;
  padding-right: 12px !important;
  margin: 0 !important;
}
.stTabs button[role="tab"] p {
  margin: 0 !important;
  font-size: 1rem !important;
  font-weight: 700 !important;
  line-height: 1.2 !important;
  white-space: nowrap !important;
}
.stTabs button[role="tab"]:hover:not([aria-selected="true"]) { background: rgba(255,255,255,0.85) !important; color: var(--brand-dd) !important; }
.stTabs button[role="tab"][aria-selected="true"] {
  background: #FFFFFF !important;
  border: 1px solid #DCD0F7 !important;
  box-shadow: 0 4px 14px rgba(109,40,217,0.14) !important;
}
.stTabs button[role="tab"][aria-selected="true"],
.stTabs button[role="tab"][aria-selected="true"] p,
.stTabs button[role="tab"][aria-selected="true"] div,
.stTabs button[role="tab"][aria-selected="true"] span { color: var(--brand-d) !important; font-weight: 800 !important; }
.stTabs button[role="tab"]:focus-visible { outline: 3px solid #C4B5FD; outline-offset: 2px; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none !important; }
div[data-baseweb="tab-panel"], div[role="tabpanel"] { padding: 0.5rem 0.25rem 0 0.25rem !important; }

/* ---------- Panels ---------- */
.panel { background:#fff; border:1px solid #EAE7F2; border-radius:24px; padding:1.35rem 1.5rem; box-shadow:0 10px 30px rgba(31,27,46,0.05); margin-bottom:0.9rem; }
.panel-kicker { font-size:0.72rem; font-weight:800; letter-spacing:0.1em; text-transform:uppercase; color: var(--brand); margin-bottom:0.35rem; }
.panel-title { font-size:1.4rem; font-weight:800; color: var(--ink); margin:0 0 0.3rem 0; letter-spacing:-0.02em; }
.panel-sub { font-size:0.93rem; color: var(--muted); margin:0; line-height:1.7; max-width:820px; }
.section-label { font-size:0.72rem; font-weight:800; letter-spacing:0.1em; text-transform:uppercase; color:#7C6F9A; margin:0.1rem 0 0.7rem 0; }

/* ---------- Stepper ---------- */
.steps { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); grid-auto-rows: 1fr; gap:10px; margin: 0.2rem 0 1rem 0; }
.step { display:flex; align-items:center; gap:10px; padding:10px 12px; border-radius:14px; background:#fff; border:1px solid var(--line);
  color:#7A748E; font-size:0.84rem; font-weight:700; transition: all .2s ease; }
.step .n { width:26px; height:26px; flex:0 0 26px; border-radius:50%; display:flex; align-items:center; justify-content:center;
  background:#F1EEF8; color:#7A748E; font-size:0.78rem; font-weight:800; }
.step.active { border-color:#C9B8FA; background: var(--brand-l); color: var(--brand-dd); }
.step.active .n { background: var(--brand); color:#fff; }
.step.done { color: var(--ok); border-color:#BFE8D6; background:#F3FBF7; }
.step.done .n { background: var(--ok); color:#fff; }

/* ---------- Upload / result ---------- */
.upload-empty { border:1.5px dashed #D5CCEA; background:linear-gradient(180deg,#FCFAFF 0%,#F7F4FF 100%); border-radius:20px; padding:2.4rem 1.2rem;
  text-align:center; min-height:320px; display:flex; flex-direction:column; align-items:center; justify-content:center; box-sizing:border-box; }
.upload-empty .icon { width:60px; height:60px; border-radius:18px; background:#F1ECFF; color: var(--brand); display:flex; align-items:center; justify-content:center;
  font-size:1.7rem; font-weight:700; margin-bottom:0.9rem; border:1px solid #E4DAFF; }
.upload-empty .t1 { font-weight:800; color:#2E2842; font-size:1.02rem; margin-bottom:0.3rem; }
.upload-empty .t2 { color:#7A748E; font-size:0.86rem; line-height:1.6; max-width:320px; }
.result-wrap { background:linear-gradient(180deg,#FCFAFF 0%,#F7F5FC 100%); border:1px solid #EAE6F3; border-radius:20px; padding:1.3rem 1.3rem; min-height:320px; box-sizing:border-box; }
.result-center { display:flex; flex-direction:column; justify-content:center; align-items:center; text-align:center; }
.result-icon { width:60px; height:60px; border-radius:18px; display:flex; align-items:center; justify-content:center; font-size:1.3rem; font-weight:800; margin-bottom:0.9rem; }
.result-icon.go { background:#F1ECFF; color: var(--brand); border:1px solid #E4DAFF; }
.result-icon.wait { background:#F6F4FA; color:#8B87A0; border:1px solid #ECE8F3; }
.result-top { font-size:0.72rem; font-weight:800; letter-spacing:0.1em; text-transform:uppercase; color:#7C6F9A; margin-bottom:0.55rem; }
.result-name { font-size:2rem; font-weight:800; color: var(--ink); letter-spacing:-0.02em; margin:0 0 0.2rem 0; line-height:1.12; }
.result-sub { color: var(--muted); font-size:0.9rem; margin-bottom:0.2rem; }
.badge { display:inline-block; padding:4px 11px; border-radius:999px; font-size:0.74rem; font-weight:800; margin: 0.2rem 0 0.3rem 0; }
.badge.high { background:#E6F7EF; color: var(--ok); }
.badge.mid  { background:#FEF3E2; color: var(--warn); }
.badge.low  { background:#FDE8E8; color: var(--bad); }
.conf-row { display:flex; align-items:center; gap:14px; margin:0.5rem 0 1rem 0; }
.conf-track { flex:1; height:12px; background:#EAE5F6; border-radius:999px; overflow:hidden; }
.conf-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#8B5CF6 0%,#6D28D9 100%); box-shadow:0 4px 10px rgba(124,58,237,0.28); }
.conf-val { font-size:1.35rem; font-weight:800; color: var(--brand-dd); min-width:72px; text-align:right; }
.prob-row { margin-bottom:0.72rem; }
.prob-head { display:flex; justify-content:space-between; gap:10px; font-size:0.84rem; margin-bottom:0.28rem; }
.prob-name { color:#3F3A50; font-weight:700; }
.prob-pct { color: var(--muted); font-weight:700; }
.prob-track { height:9px; background:#ECE8F5; border-radius:999px; overflow:hidden; }
.prob-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#C4B5FD 0%,#8B5CF6 100%); }
.prob-row.top .prob-name { color:#5B21B6; }
.prob-row.top .prob-fill { background:linear-gradient(90deg,#8B5CF6 0%,#6D28D9 100%); }

/* ---------- Stats / metrics: equal heights ---------- */
div[data-testid="stHorizontalBlock"] { align-items: stretch !important; }
div[data-testid="stColumn"] > div, div[data-testid="column"] > div { height: 100%; }
.stat-grid { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); grid-auto-rows: 1fr; gap:12px; margin: 0.2rem 0 1rem 0; }
.stat { background:#fff; border:1px solid #EBE7F3; border-radius:16px; padding:14px 18px; min-height:84px; display:flex; flex-direction:column; justify-content:center; box-sizing:border-box; }
.stat .k { font-size:0.7rem; font-weight:800; letter-spacing:0.08em; text-transform:uppercase; color:#7A748E; margin-bottom:4px; }
.stat .v { font-size:0.98rem; font-weight:800; color: var(--ink); line-height:1.35; word-break:break-word; }
div[data-testid="stMetric"] { background:linear-gradient(180deg,#FFFFFF 0%,#FCFAFF 100%); border:1px solid #E8E3F5; border-radius:18px; padding:18px 20px; box-shadow:0 4px 14px rgba(31,27,46,0.04); height:128px; min-height:128px; box-sizing:border-box; display:flex; flex-direction:column; justify-content:center; overflow:hidden; }
div[data-testid="stMetric"] label { color: var(--muted) !important; font-weight:700 !important; font-size:0.78rem !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: var(--ink); font-weight:800; font-size:1.6rem; }
div[data-testid="stMetric"] [data-testid="stMetricDelta"] { font-weight:700; }

/* ---------- Forecast table ---------- */
.fc-wrap { max-height: 420px; overflow-y: auto; border: 1px solid #E8E3F5; border-radius: 16px; background: #fff; }
.fc-table { width: 100%; border-collapse: collapse; font-size: 0.95rem; }
.fc-table thead th { position: sticky; top: 0; background: #F3F0FF; color: #4C1D95; font-weight: 800; font-size: 0.78rem;
  text-align: left; padding: 12px 14px; border-bottom: 1px solid #E2DBF1; }
.fc-table td { padding: 11px 14px; border-bottom: 1px solid #F0ECF8; color: #1F1B2E; }
.fc-table tbody tr:nth-child(even) { background: #FBFAFF; }
.fc-table td.d { font-weight: 600; color: #4B4563; }
.fc-table td.p { font-weight: 800; font-variant-numeric: tabular-nums; }
.fc-table td.c { font-weight: 800; font-variant-numeric: tabular-nums; text-align: right; }
.fc-table th:last-child { text-align: right; }
.fc-table td.up { color: #059669; }
.fc-table td.down { color: #DC2626; }

/* ---------- Buttons / inputs ---------- */
.stButton > button[kind="primary"] { background:linear-gradient(135deg,#7C3AED 0%,#6D28D9 100%); color:#fff; border:0; border-radius:14px; padding:0.8rem 1.2rem;
  font-weight:800; font-size:0.95rem; box-shadow:0 10px 22px rgba(124,58,237,0.28); min-height:50px; transition: transform .15s ease, box-shadow .15s ease; }
.stButton > button[kind="primary"]:hover { transform:translateY(-1px); box-shadow:0 14px 28px rgba(124,58,237,0.34); }
.stButton > button[kind="primary"]:disabled { opacity:0.5; box-shadow:none; transform:none; }
.stButton > button { border-radius:12px; font-weight:700; }
div[data-testid="stFileUploader"] section { border:1.5px dashed #D2C8EA; border-radius:18px; background:#FBFAFF; padding:0.8rem; min-height:110px; }
div[data-testid="stFileUploader"] section:hover { border-color:#A78BFA; background:#F7F4FF; }
div[data-testid="stDataFrame"] { border:1px solid #EBE7F3; border-radius:14px; overflow:hidden; }
div[data-testid="stImage"] img { border-radius:18px; border:1px solid #EBE7F3; }
.stAlert { border-radius:14px; }
.muted { color: var(--muted); font-size:0.86rem; line-height:1.6; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#FCFBFF 0%,#F5F2FA 100%); border-right:1px solid #EAE6F3; }
.side-brand { padding:0.2rem 0.1rem 1rem 0.1rem; margin-bottom:0.4rem; border-bottom:1px solid #EAE6F3; }
.side-brand .logo { font-size:1.4rem; font-weight:800; color: var(--ink); letter-spacing:-0.02em; }
.side-brand .logo span { color: var(--brand); }
.side-brand .tag { font-size:0.74rem; color:#7A748E; margin-top:4px; font-weight:600; }
.side-note { background:#fff; border:1px solid #EAE6F3; border-radius:14px; padding:12px 14px; font-size:0.82rem; color:#5E5873; line-height:1.6; margin-top:0.6rem; }
.side-note strong { color:#2D2640; }

/* ---------- Responsive ---------- */
@media (max-width: 760px) {
  .hero { padding: 1.4rem 1.3rem; border-radius: 22px; }
  .hero h1 { font-size: 2.1rem; }
  .stat-grid, .steps { grid-template-columns: 1fr; }
  .stTabs [role="tablist"] { padding: 6px !important; gap: 6px !important; border-radius: 16px !important; }
  .stTabs button[role="tab"] { height: 48px !important; min-height: 48px !important; padding-left: 16px !important; padding-right: 16px !important; }
  .stTabs button[role="tab"] p { font-size: 0.9rem !important; }
  div[data-testid="stMetric"] { height: auto; min-height: 110px; }
  .result-name { font-size: 1.6rem; }
}
@media (prefers-reduced-motion: reduce) {
  .stTabs [data-baseweb="tab"], .step, .stButton > button[kind="primary"] { transition: none; }
}
</style>
""", unsafe_allow_html=True)


def sidebar(t: dict, lang: str, skin_bundle: dict | None, stock_bundle: dict | None):
    with st.sidebar:
        st.markdown('<div class="side-brand"><div class="logo">Neuro<span>Vision</span></div><div class="tag">Deep learning demo workspace</div></div>', unsafe_allow_html=True)
        lang_name = st.radio("Language / Langue", ["English", "Francais"], index=0 if lang == "en" else 1, horizontal=True)
        st.markdown(f"<div class='section-label' style='margin-top:1rem;'>{t['models']}</div>", unsafe_allow_html=True)

        skin_ok = skin_bundle is not None
        stock_ok = stock_bundle is not None
        skin_name = skin_bundle["arch_label"] if skin_ok else t["missing"]
        stock_name = "GRU (2-layer)" if stock_ok else t["missing"]
        ok_html = f"<span style='color:#059669;font-weight:700;'>● {t['ready']}</span>"
        bad_html = f"<span style='color:#DC2626;font-weight:700;'>● {t['missing']}</span>"
        st.markdown(f"""<div class="side-note"><strong>{t['skin_tab']}</strong><br/>{skin_name}<br/>{ok_html if skin_ok else bad_html}</div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class="side-note"><strong>{t['stock_tab']}</strong><br/>{stock_name} · MSFT · 20d<br/>{ok_html if stock_ok else bad_html}</div>""", unsafe_allow_html=True)

        st.markdown(f"<div class='section-label' style='margin-top:1.1rem;'>{t['about']}</div>", unsafe_allow_html=True)
        with st.expander(t["skin_tab"], expanded=False):
            st.caption(t["about_skin"])
        with st.expander(t["stock_tab"], expanded=False):
            st.caption(t["about_stock"])
        st.markdown(f"<div class='side-note' style='margin-top:1rem;'><strong>Note</strong><br/>{t['note']}</div>", unsafe_allow_html=True)
    return "en" if lang_name == "English" else "fr"


def render_hero(t: dict):
    st.markdown(f"""
<div class="hero">
  <div class="eyebrow"><span class="dot"></span>{t['eyebrow']}</div>
  <h1>Neuro<span>Vision</span></h1>
  <div class="sub">{t['subtitle']}</div>
  <p>{t['lead']}</p>
  <div class="pills">
    <span class="pill accent">PyTorch</span>
    <span class="pill">CNN classifier</span>
    <span class="pill">GRU forecast</span>
    <span class="pill">Live market data</span>
  </div>
</div>""", unsafe_allow_html=True)


def prob_bars_html(probs: dict, top_label: str):
    rows = []
    for name, p in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        pct = p * 100
        top = "top" if name == top_label else ""
        rows.append(
            f"""<div class="prob-row {top}">
  <div class="prob-head"><span class="prob-name">{name}</span><span class="prob-pct">{pct:.1f}%</span></div>
  <div class="prob-track"><div class="prob-fill" style="width:{max(pct, 1.5):.2f}%"></div></div>
</div>"""
        )
    return "\n".join(rows)


def stepper_html(t: dict, has_image: bool, has_result: bool) -> str:
    states = ["done" if has_image else "active", "", ""]
    if has_image:
        states[1] = "done" if has_result else "active"
    if has_result:
        states[2] = "active"
    labels = [t["skin_step1"], t["skin_step2"], t["skin_step3"]]
    items = []
    for i, (label, state) in enumerate(zip(labels, states), start=1):
        mark = "✓" if state == "done" else str(i)
        items.append(f'<div class="step {state}"><span class="n">{mark}</span>{label}</div>')
    return f'<div class="steps">{"".join(items)}</div>'


def confidence_badge(t: dict, conf: float) -> str:
    if conf >= 0.8:
        return f'<span class="badge high">{t["conf_high"]}</span>'
    if conf >= 0.5:
        return f'<span class="badge mid">{t["conf_mid"]}</span>'
    return f'<span class="badge low">{t["conf_low"]}</span>'


def render_skin_tab(t: dict, bundle: dict | None):
    st.markdown(
        f"""<div class="panel">
  <div class="panel-kicker">{t['skin_kicker']}</div>
  <div class="panel-title">{t['skin_header']}</div>
  <p class="panel-sub">{t['skin_sub']}</p>
</div>""",
        unsafe_allow_html=True,
    )

    if bundle is None:
        st.error(t["model_missing"] + f" ({SKIN_MODEL_PATH})")
        return

    val_f1 = f"{bundle['val_f1']:.3f}" if bundle.get("val_f1") is not None else "n/a"
    st.markdown(
        f"""<div class="stat-grid">
  <div class="stat"><div class="k">{t['arch']}</div><div class="v">{bundle['arch_label']}</div></div>
  <div class="stat"><div class="k">{t['classes']}</div><div class="v">{len(bundle['classes'])}</div></div>
  <div class="stat"><div class="k">Validation F1</div><div class="v">{val_f1}</div></div>
</div>""",
        unsafe_allow_html=True,
    )

    steps_slot = st.empty()

    left, right = st.columns([1.0, 1.0], gap="large")
    with left:
        st.markdown(f"<div class='section-label'>{t['input']}</div>", unsafe_allow_html=True)
        up = st.file_uploader(t["upload"], type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed")
        image = None
        if up is not None:
            image = ImageOps.exif_transpose(Image.open(up)).convert("RGB")
            st.image(image, caption=up.name, use_container_width=True)
            if st.session_state.get("skin_result_name") != up.name:
                st.session_state.pop("skin_result", None)
        else:
            st.session_state.pop("skin_result", None)
            st.session_state.pop("skin_result_name", None)
            st.markdown(
                f"""<div class="upload-empty">
  <div class="icon">+</div>
  <div class="t1">{t['drop_hint']}</div>
  <div class="t2">{t['drop_types']}</div>
</div>""",
                unsafe_allow_html=True,
            )
        st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)
        predict = st.button(t["predict"], type="primary", use_container_width=True, disabled=(image is None))
        st.caption(t["tip"])

    with right:
        st.markdown(f"<div class='section-label'>{t['result_label']}</div>", unsafe_allow_html=True)
        if image is not None and predict:
            label, conf, probs = predict_skin(bundle, image)
            st.session_state["skin_result"] = {"label": label, "conf": conf, "probs": probs}
            st.session_state["skin_result_name"] = up.name if up else ""

        result = st.session_state.get("skin_result")
        has_result = bool(result and image is not None)
        if has_result:
            conf_pct = result["conf"] * 100
            st.markdown(
                f"""<div class="result-wrap">
  <div class="result-top">{t['analyzed']}</div>
  <div class="muted">{t['top_match']}</div>
  <div class="result-name">{result['label']}</div>
  {confidence_badge(t, result['conf'])}
  <div class="result-sub">{t['confidence']}</div>
  <div class="conf-row">
    <div class="conf-track"><div class="conf-fill" style="width:{conf_pct:.2f}%"></div></div>
    <div class="conf-val">{conf_pct:.1f}%</div>
  </div>
  <div class="section-label" style="margin-top:0.4rem;">{t['all_classes']}</div>
  {prob_bars_html(result['probs'], result['label'])}
</div>""",
                unsafe_allow_html=True,
            )
        elif image is not None:
            body = t["image_ready_body"].format(n=len(bundle["classes"]))
            st.markdown(
                f"""<div class="result-wrap result-center">
  <div class="result-icon go">Go</div>
  <div style="font-weight:800;color:#2E2842;font-size:1rem;margin-bottom:0.3rem;">{t['image_ready_title']}</div>
  <div class="muted" style="max-width:300px;">{body}</div>
</div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""<div class="result-wrap result-center">
  <div class="result-icon wait">?</div>
  <div style="font-weight:800;color:#5B566D;font-size:1rem;margin-bottom:0.3rem;">{t['awaiting']}</div>
  <div class="muted" style="max-width:300px;">{t['no_image']}</div>
</div>""",
                unsafe_allow_html=True,
            )

    steps_slot.markdown(stepper_html(t, image is not None, has_result), unsafe_allow_html=True)

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
    st.caption(t["disclaimer_skin"])


def build_forecast_chart(res: dict):
    """Static (non-zoomable) chart with thick lines, visible points and end labels."""
    c_actual, c_fc, c_ink = "#6D28D9", "#F59E0B", "#1F1B2E"
    hist = res["history"].rename(columns={"Close": "Price"}).assign(Type="Actual")
    fc = res["forecast"].rename(columns={"Predicted_Close": "Price"}).assign(Type="Forecast")
    hist["Date"] = pd.to_datetime(hist["Date"])
    fc["Date"] = pd.to_datetime(fc["Date"])
    # start the forecast line from the last actual point so the two lines connect
    lines = pd.concat([hist, hist.tail(1).assign(Type="Forecast"), fc], ignore_index=True)

    lo = float(min(hist["Price"].min(), fc["Price"].min()))
    hi = float(max(hist["Price"].max(), fc["Price"].max()))
    pad = max((hi - lo) * 0.12, 1.0)
    y_scale = alt.Scale(domain=[lo - pad, hi + pad], zero=False, nice=True)

    color = alt.Color(
        "Type:N",
        scale=alt.Scale(domain=["Actual", "Forecast"], range=[c_actual, c_fc]),
        legend=alt.Legend(orient="top-left", title=None, labelFontSize=14, labelFontWeight=700,
                          symbolType="stroke", symbolStrokeWidth=5, symbolSize=500, padding=8),
    )
    x_enc = alt.X("Date:T", title=None, axis=alt.Axis(format="%b %d", labelFontSize=13, labelColor=c_ink,
                                                     tickCount=8, grid=False, domainColor="#CFC7E6"))
    y_enc = alt.Y("Price:Q", title="Price (USD)", scale=y_scale,
                  axis=alt.Axis(format="$.0f", labelFontSize=13, titleFontSize=13, labelColor=c_ink,
                                titleColor=c_ink, gridColor="#ECE8F5", domain=False, tickCount=7))

    line_layer = alt.Chart(lines).mark_line(strokeWidth=4, strokeCap="round", strokeJoin="round").encode(
        x=x_enc, y=y_enc, color=color,
        strokeDash=alt.StrokeDash("Type:N", scale=alt.Scale(domain=["Actual", "Forecast"], range=[[1, 0], [9, 6]]), legend=None),
    )
    tip = [alt.Tooltip("Date:T", title="Date", format="%b %d, %Y"), alt.Tooltip("Price:Q", title="Price", format="$,.2f")]
    fc_points = alt.Chart(fc).mark_point(filled=True, size=70, stroke="white", strokeWidth=1.5, opacity=1).encode(
        x="Date:T", y="Price:Q", color=color, tooltip=tip)
    hist_hover = alt.Chart(hist).mark_point(size=90, opacity=0).encode(x="Date:T", y="Price:Q", tooltip=tip)

    last_actual = hist.tail(1)
    last_fc = fc.tail(1)
    divider = alt.Chart(last_actual).mark_rule(strokeDash=[4, 4], color="#9A92B5", strokeWidth=1.5).encode(x="Date:T")
    dot_a = alt.Chart(last_actual).mark_point(filled=True, size=190, color=c_actual, stroke="white", strokeWidth=2.5).encode(x="Date:T", y="Price:Q")
    dot_f = alt.Chart(last_fc).mark_point(filled=True, size=190, color=c_fc, stroke="white", strokeWidth=2.5).encode(x="Date:T", y="Price:Q")
    lab_a = alt.Chart(last_actual).mark_text(align="right", dx=-12, dy=-16, fontSize=14, fontWeight=800, color=c_actual).encode(
        x="Date:T", y="Price:Q", text=alt.Text("Price:Q", format="$,.2f"))
    lab_f = alt.Chart(last_fc).mark_text(align="right", dx=-4, dy=-16, fontSize=14, fontWeight=800, color="#B45309").encode(
        x="Date:T", y="Price:Q", text=alt.Text("Price:Q", format="$,.2f"))

    chart = alt.layer(divider, line_layer, hist_hover, fc_points, dot_a, dot_f, lab_a, lab_f).properties(height=400)
    return chart.configure_view(strokeWidth=0).configure(background="transparent")


def forecast_table_html(res: dict) -> str:
    last = res["last_price"]
    rows = []
    for d, p in zip(pd.to_datetime(res["forecast"]["Date"]), res["forecast"]["Predicted_Close"]):
        chg = (float(p) / last - 1) * 100
        cls = "up" if chg >= 0 else "down"
        rows.append(
            f"<tr><td class='d'>{d.strftime('%a, %b %d')}</td><td class='p'>${float(p):,.2f}</td>"
            f"<td class='c {cls}'>{chg:+.2f}%</td></tr>"
        )
    return (
        "<div class='fc-wrap'><table class='fc-table'><thead><tr><th>Date</th><th>Predicted close</th><th>vs last</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def render_stock_tab(t: dict, bundle: dict | None):
    st.markdown(
        f"""<div class="panel">
  <div class="panel-kicker">{t['forecast_kicker']}</div>
  <div class="panel-title">{t['stock_header']}</div>
  <p class="panel-sub">{t['stock_sub']}</p>
</div>""",
        unsafe_allow_html=True,
    )

    if bundle is None:
        st.error(t["model_missing"] + f" ({STOCK_MODEL_PATH})")
        return

    st.markdown(
        f"""<div class="stat-grid">
  <div class="stat"><div class="k">{t['ticker']}</div><div class="v">{STOCK_TICKER}</div></div>
  <div class="stat"><div class="k">{t['window']}</div><div class="v">{bundle.get('lookback', 60)} days</div></div>
  <div class="stat"><div class="k">{t['horizon_label']}</div><div class="v">{bundle.get('horizon', 20)} business days</div></div>
</div>""",
        unsafe_allow_html=True,
    )

    ctrl1, ctrl2 = st.columns([0.28, 0.72])
    with ctrl1:
        run = st.button(t["run_forecast"], type="primary", use_container_width=True)
    with ctrl2:
        st.markdown(f"<div style='padding-top:0.85rem;' class='muted'>{t['live_data']}</div>", unsafe_allow_html=True)

    if "forecast_done" not in st.session_state:
        st.session_state["forecast_done"] = False
    if run or not st.session_state["forecast_done"]:
        try:
            with st.spinner(t["running"]):
                res = forecast_stock(bundle)
            st.session_state["forecast_res"] = res
            st.session_state["forecast_done"] = True
        except Exception as e:
            st.error(f"{t['failed']}: {e}")

    res = st.session_state.get("forecast_res")
    if not res:
        return

    if res["warning"] == "offline":
        st.warning(t["warn_offline"])
    elif res["warning"] == "flat":
        st.warning(t["warn_flat"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(t["last_close"], f"${res['last_price']:.2f}")
    delta_next = res["next_price"] - res["last_price"]
    c2.metric(t["next_day"], f"${res['next_price']:.2f}", delta=f"{delta_next:+.2f}")
    change = (res["horizon_price"] / res["last_price"] - 1) * 100
    c3.metric(t["horizon"], f"{change:+.2f}%", delta=f"${res['horizon_price'] - res['last_price']:+.2f}")
    rmse = res.get("rmse")
    base = res.get("baseline_rmse")
    rmse_txt = "n/a" if rmse is None else f"{rmse:.2f}" + ("" if base is None else f" / {base:.2f}")
    c4.metric(t["rmse"], rmse_txt)

    st.caption(f"{t['source']}: {res['source']}  ·  {t['data']}: {res['data_source']}  ·  {t['ticker']}: {STOCK_TICKER}")

    st.markdown(f"<div class='section-label'>{t['chart']}</div>", unsafe_allow_html=True)
    st.altair_chart(build_forecast_chart(res), use_container_width=True, theme=None)

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='section-label'>{t['table']}</div>", unsafe_allow_html=True)
    st.markdown(forecast_table_html(res), unsafe_allow_html=True)

    st.caption(t["disclaimer_stock"])


def main():
    st.set_page_config(page_title="NeuroVision", page_icon="NV", layout="wide", initial_sidebar_state="expanded")
    inject_css()

    skin_bundle = load_skin_bundle()
    stock_bundle = load_stock_bundle()

    default_lang = st.session_state.get("lang", "en")
    t_default = TEXT[default_lang]
    chosen = sidebar(t_default, default_lang, skin_bundle, stock_bundle)
    if chosen != default_lang:
        st.session_state["lang"] = chosen
        st.rerun()
    lang = st.session_state.get("lang", "en")
    t = TEXT[lang]

    render_hero(t)

    tab_skin, tab_stock = st.tabs([t['skin_tab'], t['stock_tab']])
    with tab_skin:
        render_skin_tab(t, skin_bundle)
    with tab_stock:
        render_stock_tab(t, stock_bundle)


main()