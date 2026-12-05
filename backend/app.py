from __future__ import annotations

import os
from pathlib import Path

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
        "skin_step1": "1. Upload a skin photo",
        "skin_step2": "2. Run the CNN analysis",
        "skin_step3": "3. Review probabilities",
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
        "skin_step1": "1. Deposez une photo",
        "skin_step2": "2. Lancez l'analyse CNN",
        "skin_step3": "3. Consultez les probabilites",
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
    },
}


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

def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
.stApp { background: radial-gradient(900px 500px at 8% -10%, rgba(124,58,237,0.16), transparent 60%), radial-gradient(700px 420px at 92% 0%, rgba(99,102,241,0.10), transparent 55%), linear-gradient(180deg, #F8F7FC 0%, #F3F1F9 100%); }
.block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1280px; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.hero { position: relative; padding: 2.2rem 2.4rem; border-radius: 28px; border: 1px solid rgba(124,58,237,0.13); background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(249,246,255,0.97) 55%, rgba(244,246,255,0.95) 100%); box-shadow: 0 18px 55px rgba(79,42,160,0.09), 0 2px 6px rgba(0,0,0,0.02); margin-bottom: 1.1rem; overflow: hidden; }
.hero:before { content:""; position:absolute; top:-120px; right:-60px; width:340px; height:340px; background: radial-gradient(circle at 35% 35%, #D8CCFF 0%, #8B5CF6 38%, transparent 72%); opacity:0.32; filter: blur(8px); pointer-events:none; }
.hero .eyebrow { display:inline-flex; align-items:center; gap:8px; font-size:0.72rem; font-weight:800; letter-spacing:0.16em; text-transform:uppercase; color:#7C3AED; margin-bottom:0.65rem; position:relative; }
.hero .eyebrow .dot { width:7px; height:7px; background:#7C3AED; border-radius:50%; box-shadow:0 0 0 4px rgba(124,58,237,0.12); display:inline-block; }
.hero h1 { margin:0 0 0.35rem 0; font-size:2.7rem; line-height:1.05; letter-spacing:-0.04em; color:#1F1B2E; font-weight:800; position:relative; }
.hero h1 span { color:#7C3AED; }
.hero .sub { font-size:1.02rem; color:#4B4563; font-weight:600; margin-bottom:0.55rem; position:relative; }
.hero p { margin:0; color:#6B6680; font-size:0.98rem; line-height:1.75; max-width:760px; position:relative; }
.pills { margin-top:1rem; display:flex; gap:10px; flex-wrap:wrap; position:relative; }
.pill { padding:7px 14px; border-radius:999px; font-size:0.73rem; font-weight:700; background:#FFFFFF; border:1px solid #E6E1F5; color:#5B4B8A; box-shadow:0 1px 2px rgba(0,0,0,0.03); }
.pill.accent { background:#F3F0FF; color:#6D28D9; border-color:#DDD6FE; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: #EFEBF7; padding: 5px; border-radius: 16px; border: 1px solid #E5DFF1; box-shadow: none; width: 100%; }
.stTabs [data-baseweb="tab"] { flex: 1; height: 50px; border-radius: 12px; padding: 0 20px; font-weight: 700; color:#6B6580; font-size:0.94rem; justify-content: center; background: transparent; }
.stTabs [data-baseweb="tab"]:hover { background: rgba(255,255,255,0.6); color:#4C1D95; }
.stTabs [aria-selected="true"] { background: #FFFFFF !important; color:#6D28D9 !important; box-shadow: 0 2px 10px rgba(31,27,46,0.08) !important; border: 1px solid #E8E1F5 !important; }
.stTabs [aria-selected="true"] p, .stTabs [aria-selected="true"] div, .stTabs [aria-selected="true"] span { color:#6D28D9 !important; font-weight:800 !important; }
.stTabs [data-baseweb="tab"] p { margin:0; font-size:0.94rem; font-weight:700; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
div[data-baseweb="tab-panel"] { padding-top: 1rem; }
.panel { background:#FFFFFF; border:1px solid #EAE7F2; border-radius:24px; padding:1.35rem 1.5rem; box-shadow:0 10px 30px rgba(31,27,46,0.05); margin-bottom:0.2rem; }
.panel-kicker { font-size:0.7rem; font-weight:800; letter-spacing:0.14em; text-transform:uppercase; color:#7C3AED; margin-bottom:0.35rem; }
.panel-title { font-size:1.35rem; font-weight:800; color:#1F1B2E; margin:0 0 0.3rem 0; letter-spacing:-0.02em; }
.panel-sub { font-size:0.92rem; color:#6F6A84; margin:0; line-height:1.7; max-width:820px; }
.section-label { font-size:0.7rem; font-weight:800; letter-spacing:0.13em; text-transform:uppercase; color:#7C6F9A; margin:0.1rem 0 0.7rem 0; }
.upload-empty { border:1.5px dashed #D5CCEA; background:linear-gradient(180deg,#FCFAFF 0%,#F7F4FF 100%); border-radius:20px; padding:2.4rem 1.2rem; text-align:center; min-height:280px; display:flex; flex-direction:column; align-items:center; justify-content:center; }
.upload-empty .icon { width:60px; height:60px; border-radius:18px; background:#F1ECFF; color:#7C3AED; display:flex; align-items:center; justify-content:center; font-size:1.7rem; font-weight:700; margin-bottom:0.9rem; border:1px solid #E4DAFF; }
.upload-empty .t1 { font-weight:800; color:#2E2842; font-size:1.02rem; margin-bottom:0.3rem; }
.upload-empty .t2 { color:#7A748E; font-size:0.86rem; line-height:1.6; max-width:320px; }
.result-wrap { background:linear-gradient(180deg,#FCFAFF 0%,#F7F5FC 100%); border:1px solid #EAE6F3; border-radius:20px; padding:1.25rem 1.25rem; min-height:280px; }
.result-top { font-size:0.72rem; font-weight:800; letter-spacing:0.12em; text-transform:uppercase; color:#7C6F9A; margin-bottom:0.55rem; }
.result-name { font-size:2rem; font-weight:800; color:#1F1B2E; letter-spacing:-0.02em; margin:0 0 0.2rem 0; line-height:1.12; }
.result-sub { color:#6F6A84; font-size:0.9rem; margin-bottom:0.9rem; }
.conf-row { display:flex; align-items:center; gap:14px; margin:0.7rem 0 1rem 0; }
.conf-track { flex:1; height:12px; background:#EAE5F6; border-radius:999px; overflow:hidden; }
.conf-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#8B5CF6 0%,#6D28D9 100%); box-shadow:0 4px 10px rgba(124,58,237,0.28); }
.conf-val { font-size:1.35rem; font-weight:800; color:#4C1D95; min-width:72px; text-align:right; }
.prob-row { margin-bottom:0.72rem; }
.prob-head { display:flex; justify-content:space-between; gap:10px; font-size:0.84rem; margin-bottom:0.28rem; }
.prob-name { color:#3F3A50; font-weight:700; }
.prob-pct { color:#6F6A84; font-weight:700; }
.prob-track { height:9px; background:#ECE8F5; border-radius:999px; overflow:hidden; }
.prob-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#C4B5FD 0%,#8B5CF6 100%); }
.prob-row.top .prob-name { color:#5B21B6; }
.prob-row.top .prob-fill { background:linear-gradient(90deg,#8B5CF6 0%,#6D28D9 100%); }
.stat-grid { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:12px; margin: 0.2rem 0 1rem 0; }
.stat { background:#FCFAFF; border:1px solid #EBE7F3; border-radius:16px; padding:12px 14px; }
.stat .k { font-size:0.68rem; font-weight:800; letter-spacing:0.1em; text-transform:uppercase; color:#7A748E; margin-bottom:4px; }
.stat .v { font-size:0.98rem; font-weight:800; color:#1F1B2E; line-height:1.35; word-break:break-word; }
div[data-testid="stMetric"] { background:linear-gradient(180deg,#FFFFFF 0%,#FCFAFF 100%); border:1px solid #E8E3F5; border-radius:18px; padding:16px 18px; box-shadow:0 4px 14px rgba(31,27,46,0.04); }
div[data-testid="stMetric"] label { color:#6F6A84 !important; font-weight:700 !important; font-size:0.76rem !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:#1F1B2E; font-weight:800; font-size:1.6rem; }
div[data-testid="stMetric"] [data-testid="stMetricDelta"] { font-weight:700; }
.stButton > button[kind="primary"] { background:linear-gradient(135deg,#7C3AED 0%,#6D28D9 100%); color:#fff; border:0; border-radius:14px; padding:0.8rem 1.2rem; font-weight:800; font-size:0.95rem; box-shadow:0 10px 22px rgba(124,58,237,0.28); min-height:50px; }
.stButton > button[kind="primary"]:hover { transform:translateY(-1px); box-shadow:0 14px 28px rgba(124,58,237,0.34); }
.stButton > button[kind="primary"]:disabled { opacity:0.55; box-shadow:none; transform:none; }
.stButton > button { border-radius:12px; font-weight:700; }
div[data-testid="stFileUploader"] section { border:1.5px dashed #D2C8EA; border-radius:18px; background:#FBFAFF; padding:0.8rem; min-height:110px; }
div[data-testid="stFileUploader"] section:hover { border-color:#A78BFA; background:#F7F4FF; }
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#FCFBFF 0%,#F5F2FA 100%); border-right:1px solid #EAE6F3; }
.side-brand { padding:0.2rem 0.1rem 1rem 0.1rem; margin-bottom:0.4rem; border-bottom:1px solid #EAE6F3; }
.side-brand .logo { font-size:1.4rem; font-weight:800; color:#1F1B2E; letter-spacing:-0.02em; }
.side-brand .logo span { color:#7C3AED; }
.side-brand .tag { font-size:0.72rem; color:#7A748E; margin-top:4px; font-weight:600; }
.side-note { background:#FFFFFF; border:1px solid #EAE6F3; border-radius:14px; padding:12px 14px; font-size:0.8rem; color:#5E5873; line-height:1.6; margin-top:0.6rem; }
.side-note strong { color:#2D2640; }
div[data-testid="stDataFrame"] { border:1px solid #EBE7F3; border-radius:14px; overflow:hidden; }
.stAlert { border-radius:14px; }
.muted { color:#6F6A84; font-size:0.86rem; line-height:1.6; }
div[data-testid="stImage"] img { border-radius:18px; border:1px solid #EBE7F3; }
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
        skin_status = f"<span style='color:#059669;font-weight:700;'>● {t['ready']}</span>" if skin_ok else f"<span style='color:#DC2626;font-weight:700;'>● {t['missing']}</span>"
        stock_status = f"<span style='color:#059669;font-weight:700;'>● {t['ready']}</span>" if stock_ok else f"<span style='color:#DC2626;font-weight:700;'>● {t['missing']}</span>"
        st.markdown(f"""<div class="side-note"><strong>{t['skin_tab']}</strong><br/>{skin_name}<br/>{skin_status}</div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class="side-note"><strong>{t['stock_tab']}</strong><br/>{stock_name} · MSFT · 20d<br/>{stock_status}</div>""", unsafe_allow_html=True)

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
  <div class="prob-track"><div class="prob-fill" style="width:{max(pct,1.5):.2f}%"></div></div>
</div>"""
        )
    return "\n".join(rows)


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

    st.markdown(
        f"""<div class="stat-grid">
  <div class="stat"><div class="k">{t['arch']}</div><div class="v">{bundle['arch_label']}</div></div>
  <div class="stat"><div class="k">{t['classes']}</div><div class="v">{len(bundle['classes'])} classes</div></div>
  <div class="stat"><div class="k">Validation F1</div><div class="v">{f"{bundle['val_f1']:.3f}" if bundle.get('val_f1') is not None else "n/a"}</div></div>
</div>""",
        unsafe_allow_html=True,
    )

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
        st.caption("Tip: use a close, well-lit image of the affected skin area.")

    with right:
        st.markdown(f"<div class='section-label'>{t['result_label']}</div>", unsafe_allow_html=True)
        if image is not None and predict:
            label, conf, probs = predict_skin(bundle, image)
            st.session_state["skin_result"] = {"label": label, "conf": conf, "probs": probs}
            st.session_state["skin_result_name"] = up.name if up else ""

        result = st.session_state.get("skin_result")
        if result and image is not None:
            conf_pct = result["conf"] * 100
            st.markdown(
                f"""<div class="result-wrap">
  <div class="result-top">{t['analyzed']}</div>
  <div class="muted" style="margin-bottom:0.2rem;">{t['top_match']}</div>
  <div class="result-name">{result['label']}</div>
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
            st.markdown(
                f"""<div class="result-wrap" style="display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;">
  <div style="width:60px;height:60px;border-radius:18px;background:#F1ECFF;color:#7C3AED;display:flex;align-items:center;justify-content:center;font-size:1.3rem;font-weight:800;margin-bottom:0.9rem;border:1px solid #E4DAFF;">Go</div>
  <div style="font-weight:800;color:#2E2842;font-size:1rem;margin-bottom:0.3rem;">Image ready</div>
  <div class="muted" style="max-width:300px;">Click <strong>Analyze image</strong> to get class probabilities for {len(bundle['classes'])} conditions.</div>
</div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""<div class="result-wrap" style="display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;">
  <div style="width:60px;height:60px;border-radius:18px;background:#F6F4FA;color:#8B87A0;display:flex;align-items:center;justify-content:center;font-size:1.4rem;font-weight:800;margin-bottom:0.9rem;border:1px solid #ECE8F3;">?</div>
  <div style="font-weight:800;color:#5B566D;font-size:1rem;margin-bottom:0.3rem;">{t['awaiting']}</div>
  <div class="muted" style="max-width:300px;">{t['no_image']}</div>
</div>""",
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
    st.caption(t["disclaimer_skin"])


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
            with st.spinner("Running forecast..."):
                res = forecast_stock(bundle)
            st.session_state["forecast_res"] = res
            st.session_state["forecast_done"] = True
        except Exception as e:
            st.error(f"Forecast failed: {e}")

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
    c3.metric(t["horizon"], f"{change:+.2f}%", delta=f"${res['horizon_price']-res['last_price']:+.2f}")
    rmse = res.get("rmse")
    base = res.get("baseline_rmse")
    rmse_txt = "n/a" if rmse is None else f"{rmse:.2f}" + ("" if base is None else f" / {base:.2f}")
    c4.metric(t["rmse"], rmse_txt)

    st.caption(f"{t['source']}: {res['source']}  ·  Data: {res['data_source']}  ·  Ticker: {STOCK_TICKER}")

    chart_col, table_col = st.columns([1.35, 0.65], gap="large")
    with chart_col:
        st.markdown(f"<div class='section-label'>{t['chart']}</div>", unsafe_allow_html=True)
        chart_df = pd.concat([
            res["history"].rename(columns={"Close": "Price"}).assign(Type="Actual"),
            res["forecast"].rename(columns={"Predicted_Close": "Price"}).assign(Type="Forecast"),
        ], ignore_index=True)
        chart_df["Date"] = pd.to_datetime(chart_df["Date"])
        st.line_chart(chart_df, x="Date", y="Price", color="Type", height=390)
    with table_col:
        st.markdown(f"<div class='section-label'>{t['table']}</div>", unsafe_allow_html=True)
        out = res["forecast"].copy()
        out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
        out["Predicted_Close"] = out["Predicted_Close"].map(lambda v: round(float(v), 2))
        out = out.rename(columns={"Predicted_Close": "Predicted close (USD)"})
        st.dataframe(out, use_container_width=True, hide_index=True, height=390)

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

    tab_skin, tab_stock = st.tabs([t["skin_tab"], t["stock_tab"]])
    with tab_skin:
        render_skin_tab(t, skin_bundle)
    with tab_stock:
        render_stock_tab(t, stock_bundle)


main()
