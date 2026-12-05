from __future__ import annotations

import io
import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from flask import Flask, flash, g, jsonify, redirect, render_template, request, session, url_for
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

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "neurovision-local-dev-key")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

TRANSLATIONS = {
    "en": {
        "brand": "NeuroVision",
        "nav_skin": "Skin classifier",
        "nav_stock": "Stock forecast",
        "hero_eyebrow": "Deep learning, made clear",
        "hero_title": "Two models. One clean workspace.",
        "hero_text": "Upload a skin image for a CNN diagnosis preview, or generate Microsoft's next 20 business-day prices with a GRU forecast.",
        "badge_pytorch": "PyTorch",
        "badge_cnn": "CNN model",
        "badge_gru": "GRU forecast",
        "skin_title": "Skin disease classifier",
        "skin_subtitle": "Transfer CNN trained on the local skin dataset",
        "skin_drop": "Drop an image here or click to browse",
        "skin_hint": "PNG, JPG or WEBP · max 8 MB",
        "skin_button": "Analyze image",
        "skin_loading": "Analyzing…",
        "skin_result": "Prediction",
        "skin_confidence": "Confidence",
        "skin_probabilities": "Class probabilities",
        "skin_empty": "Your result will appear here.",
        "stock_title": "Microsoft 20-day forecast",
        "stock_subtitle": "Direct multi-output GRU on adjusted close",
        "stock_button": "Refresh forecast",
        "stock_loading": "Forecasting…",
        "stock_next": "Next business day",
        "stock_horizon": "20-day horizon",
        "stock_table_date": "Date",
        "stock_table_price": "Forecast",
        "stock_table_day": "Day",
        "stock_metrics": "Test RMSE",
        "stock_source": "Source",
        "footer": "NeuroVision · Master's deep learning project",
        "lang_label": "FR",
        "ready": "Models loaded",
        "not_ready": "Waiting for model files",
        "error_predict": "Could not analyze the image. Please try another file.",
        "error_forecast": "Forecast is temporarily unavailable.",
        "invalid_file": "Please choose a PNG, JPG or WEBP image.",
        "no_file": "Please choose an image first.",
        "model_missing": "No checkpoint found yet",
        "baseline_fallback": "Flat baseline fallback",
        "saved_output": "Saved notebook output",
        "gru_model": "GRU checkpoint",
        "chart_title": "Recent actuals vs 20-day forecast",
        "actual": "Actual",
        "forecast": "Forecast",
    },
    "fr": {
        "brand": "NeuroVision",
        "nav_skin": "Classificateur peau",
        "nav_stock": "Prévision bourse",
        "hero_eyebrow": "Le deep learning, en clair",
        "hero_title": "Deux modèles. Un espace propre.",
        "hero_text": "Déposez une image de peau pour un aperçu CNN, ou générez les 20 prochains jours boursiers de Microsoft avec un GRU.",
        "badge_pytorch": "PyTorch",
        "badge_cnn": "Modèle CNN",
        "badge_gru": "Prévision GRU",
        "skin_title": "Classificateur de maladies cutanées",
        "skin_subtitle": "Modèle CNN de transfert entraîné sur le jeu de données cutanées local",
        "skin_drop": "Déposez une image ici ou cliquez pour parcourir",
        "skin_hint": "PNG, JPG ou WEBP · max 8 Mo",
        "skin_button": "Analyser l'image",
        "skin_loading": "Analyse…",
        "skin_result": "Prédiction",
        "skin_confidence": "Confiance",
        "skin_probabilities": "Probabilités par classe",
        "skin_empty": "Votre résultat apparaîtra ici.",
        "stock_title": "Prévision Microsoft sur 20 jours",
        "stock_subtitle": "GRU multi-sorties sur le prix ajusté",
        "stock_button": "Actualiser la prévision",
        "stock_loading": "Prévision…",
        "stock_next": "Prochain jour ouvré",
        "stock_horizon": "Horizon 20 jours",
        "stock_table_date": "Date",
        "stock_table_price": "Prévision",
        "stock_table_day": "Jour",
        "stock_metrics": "RMSE test",
        "stock_source": "Source",
        "footer": "NeuroVision · Projet master deep learning",
        "lang_label": "EN",
        "ready": "Modèles chargés",
        "not_ready": "En attente des fichiers modèle",
        "error_predict": "Impossible d'analyser l'image. Essayez un autre fichier.",
        "error_forecast": "La prévision est temporairement indisponible.",
        "invalid_file": "Choisissez une image PNG, JPG ou WEBP.",
        "no_file": "Choisissez d'abord une image.",
        "model_missing": "Aucun checkpoint trouvé",
        "baseline_fallback": "Repli baseline constant",
        "saved_output": "Sortie notebook sauvegardée",
        "gru_model": "Checkpoint GRU",
        "chart_title": "Réel récent vs prévision 20 jours",
        "actual": "Réel",
        "forecast": "Prévision",
    },
}

JS_KEYS = [
    "error_predict", "error_forecast", "invalid_file", "no_file", "skin_loading",
    "stock_loading", "actual", "forecast", "stock_next", "stock_source",
    "baseline_fallback", "saved_output", "gru_model", "chart_title",
]


class ModelNotReady(Exception):
    pass


class SkinScratchCNN(nn.Module):
    def __init__(self, dropout: float = 0.3, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


class GRUModel(nn.Module):
    """Legacy 1-feature GRU used by the old notebook artifact."""
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=2, output_dim=20, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        sequence_output, _ = self.gru(x)
        return self.fc(sequence_output[:, -1, :])


class StockGRU(nn.Module):
    """Return-based 2-layer GRU (matches Microsoft_GRU_Timeseries_fixed.ipynb)."""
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
        predictions = self.fc(last_output)
        return predictions.unsqueeze(-1)


_skin_lock = threading.Lock()
_gru_lock = threading.Lock()
_skin_cache = {}
_gru_cache = {}

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


@app.before_request
def set_language():
    requested = request.args.get("lang")
    if requested in TRANSLATIONS:
        session["lang"] = requested
    g.lang = session.get("lang", "en")
    if g.lang not in TRANSLATIONS:
        g.lang = "en"
    g.t = TRANSLATIONS[g.lang]


@app.context_processor
def inject_i18n():
    return {
        "lang": g.lang,
        "t": g.t,
        "other_lang": "fr" if g.lang == "en" else "en",
        "js_strings": {key: g.t[key] for key in JS_KEYS},
    }


@app.errorhandler(ModelNotReady)
def handle_model_not_ready(error):
    if request.path.startswith("/api/"):
        return jsonify({"ready": False, "error": str(error)}), 503
    flash(str(error), "warning")
    return redirect(url_for("index"))


@app.errorhandler(413)
def handle_too_large(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "File too large. Maximum size is 8 MB."}), 413
    flash("File too large. Maximum size is 8 MB.", "warning")
    return redirect(url_for("index"))


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


ARCH_ALIASES = {
    "mobilenet_v3_large": "mobilenet_v3",
    "mobilenetv3": "mobilenet_v3",
    "mobilenet_v3": "mobilenet_v3",
    "mobilenet_v2": "mobilenet_v2",
    "mobilenetv2": "mobilenet_v2",
    "resnet18": "resnet18",
    "densenet121": "densenet121",
    "efficientnet_b0": "efficientnet_b0",
    "efficientnet-b0": "efficientnet_b0",
    "scratch_cnn": "SkinScratchCNN",
    "skinscratchcnn": "SkinScratchCNN",
}


def normalize_arch(arch: str | None) -> str:
    if not arch:
        return "SkinScratchCNN"
    return ARCH_ALIASES.get(str(arch).strip().lower(), str(arch))


def infer_arch_from_state(state_dict: dict) -> str | None:
    keys = list(state_dict.keys())
    if not keys:
        return None
    if any(key.startswith("features.denseblock") for key in keys):
        return "densenet121"
    if any(key.startswith("features.0.0") or "classifier.3.weight" in key for key in keys):
        if any("features.0.0" in key for key in keys):
            return "mobilenet_v3"
    if any(key.startswith("classifier.1.weight") and key.startswith("classifier.1.") for key in keys) and any(key.startswith("features.0.1") for key in keys):
        return "efficientnet_b0"
    if any(key.startswith("layer1.") and key == "fc.weight" for key in keys):
        return "resnet18"
    if any(key.startswith("features.0.0") for key in keys) and any(key == "classifier.1.weight" for key in keys):
        return "mobilenet_v2"
    if any(key.startswith("head.") and key.startswith("features.") for key in keys):
        return "SkinScratchCNN"
    return None


def format_arch_name(arch: str | None) -> str:
    names = {
        "densenet121": "DenseNet121",
        "mobilenet_v3": "MobileNetV3-Large",
        "mobilenet_v2": "MobileNetV2",
        "resnet18": "ResNet18",
        "efficientnet_b0": "EfficientNet-B0",
        "SkinScratchCNN": "Scratch CNN",
    }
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
        in_features = base.classifier[3].in_features
        base.classifier[3] = nn.Linear(in_features, num_classes)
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
        in_features = base.classifier.in_features
        base.classifier = nn.Linear(in_features, num_classes)
        model = base
    elif arch == "efficientnet_b0":
        base = models.efficientnet_b0(weights=None)
        in_features = base.classifier[1].in_features
        base.classifier[1] = nn.Linear(in_features, num_classes)
        model = base
    else:
        raise ModelNotReady(f"Unsupported skin checkpoint architecture: {arch}")

    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()
    return model, arch


def get_skin_bundle():
    with _skin_lock:
        if _skin_cache:
            return _skin_cache
        if not SKIN_MODEL_PATH.exists():
            raise ModelNotReady(f"Skin checkpoint is missing: {SKIN_MODEL_PATH}")
        checkpoint = torch.load(SKIN_MODEL_PATH, map_location=DEVICE, weights_only=False)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint and "model_state" not in checkpoint:
            checkpoint = {**checkpoint, "model_state": checkpoint["state_dict"]}
        if isinstance(checkpoint, dict) and "model_state" not in checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            checkpoint = {"model_state": checkpoint}

        if not isinstance(checkpoint, dict):
            raise ModelNotReady("Skin checkpoint format is unsupported.")

        state_dict = checkpoint.get("model_state")
        classes = checkpoint.get("classes") or checkpoint.get("class_names") or checkpoint.get("labels")
        if not isinstance(state_dict, dict):
            raise ModelNotReady("Skin checkpoint is missing model_state.")
        if not classes:
            raise ModelNotReady("Skin checkpoint is missing class names (classes/class_names/labels).")

        classes = [str(name) for name in classes]
        arch = normalize_arch(checkpoint.get("arch") or checkpoint.get("model") or infer_arch_from_state(state_dict))
        size = int(checkpoint.get("img_size") or checkpoint.get("image_size") or 224)
        mean = [float(value) for value in checkpoint.get("mean", [0.485, 0.456, 0.406])]
        std = [float(value) for value in checkpoint.get("std", [0.229, 0.224, 0.225])]

        model, resolved_arch = build_skin_model({**checkpoint, "arch": arch, "model_state": state_dict}, len(classes))
        transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        _skin_cache.update({
            "model": model,
            "transform": transform,
            "classes": classes,
            "path": SKIN_MODEL_PATH.name,
            "arch": resolved_arch,
            "arch_label": format_arch_name(resolved_arch),
            "val_f1": checkpoint.get("best_val_f1") or checkpoint.get("val_f1") or checkpoint.get("f1"),
        })
        return _skin_cache


def skin_status():
    if not SKIN_MODEL_PATH.exists():
        return {"available": False, "path": None, "arch": None, "arch_label": None, "val_f1": None}
    try:
        checkpoint = torch.load(SKIN_MODEL_PATH, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model_state", {})
        arch = normalize_arch(checkpoint.get("arch") or infer_arch_from_state(state_dict))
        return {
            "available": True,
            "path": SKIN_MODEL_PATH.name,
            "arch": arch,
            "arch_label": format_arch_name(arch),
            "val_f1": checkpoint.get("best_val_f1") or checkpoint.get("val_f1"),
        }
    except Exception:
        return {"available": True, "path": SKIN_MODEL_PATH.name, "arch": "unknown", "arch_label": "Unknown model", "val_f1": None}


def get_gru_bundle():
    with _gru_lock:
        if _gru_cache:
            return _gru_cache
        if not STOCK_MODEL_PATH.exists():
            raise ModelNotReady(f"Stock model is missing: {STOCK_MODEL_PATH}")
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
        _gru_cache.update({
            "model": model,
            "lookback": int(checkpoint.get("lookback", 60)),
            "horizon": int(checkpoint.get("horizon", 20)),
            "input_features": checkpoint.get("input_features", ["Open","High","Low","Volume","Close"]),
            "x_mean": np.array(checkpoint["x_scaler_mean"], dtype=np.float32),
            "x_scale": np.array(checkpoint["x_scaler_scale"], dtype=np.float32),
            "y_mean": np.array(checkpoint["y_scaler_mean"], dtype=np.float32),
            "y_scale": np.array(checkpoint["y_scaler_scale"], dtype=np.float32),
            "rmse": checkpoint.get("test_rmse"),
            "baseline_rmse": checkpoint.get("baseline_rmse"),
            "fallback_recent_data": checkpoint.get("fallback_recent_data"),
        })
        return _gru_cache


def scale_values(values, scale_min, scale):
    return np.asarray(values, dtype=np.float32) * scale + scale_min


def inverse_scale_values(values, scale_min, scale):
    return (np.asarray(values, dtype=np.float64) - scale_min) / scale


def future_business_dates(last_date, count):
    dates = []
    cursor = pd.Timestamp(last_date)
    while len(dates) < count:
        cursor += pd.Timedelta(days=1)
        if cursor.weekday() < 5:
            dates.append(cursor.strftime("%Y-%m-%d"))
    return dates


def valid_prices(values, last_price):
    array = np.asarray(values, dtype=float)
    return bool(np.isfinite(array).all() and (array > 0).all() and (array < last_price * 4).all())


def fetch_recent_stock_data(ticker: str, lookback_days: int = 120) -> pd.DataFrame:
    import yfinance as yf
    # fetch enough calendar days to cover lookback business days + returns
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
    # Prefer fallback data embedded in the model artifact (portable, no extra CSV needed)
    if bundle and bundle.get("fallback_recent_data"):
        data = pd.DataFrame(bundle["fallback_recent_data"])
        data.columns = [str(c).lower().replace(" ", "_") for c in data.columns]
        if "date" in data.columns:
            data["date"] = pd.to_datetime(data["date"])
        return data

    # Optional local CSV fallback
    if STOCK_FALLBACK_CSV.exists():
        data = pd.read_csv(STOCK_FALLBACK_CSV)
        data.columns = [str(c).lower().replace(" ", "_") for c in data.columns]
        if "date" not in data.columns:
            raise ModelNotReady("Fallback stock CSV is missing a date column.")
        return data

    raise ModelNotReady("Stock model needs recent data, but no internet and no offline fallback were available.")


def forecast_payload():
    bundle = get_gru_bundle()
    features = bundle["input_features"]
    lookback = int(bundle["lookback"])
    horizon = int(bundle["horizon"])

    warning = None
    try:
        frame = fetch_recent_stock_data(STOCK_TICKER, lookback_days=lookback + 40)
        data_source = "live"
    except Exception:
        frame = load_fallback_stock_data(bundle)
        data_source = "offline"
        warning = "Live market data unavailable; used offline fallback data bundled with the model."

    missing = [f for f in features if f.lower() not in frame.columns]
    if missing:
        raise ModelNotReady(f"Stock data missing columns: {missing}")

    raw = frame[["date"] + [f.lower() for f in features]].dropna().copy()
    if len(raw) < lookback + 2:
        raise ModelNotReady("Not enough market data to build a forecast window.")

    close_col = "close" if "close" in raw.columns else features[-1].lower()
    actual_values = raw[close_col].astype(float).to_numpy()
    actual_dates = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    last_price = float(actual_values[-1])
    history_size = min(60, len(actual_values))
    history = [
        {"date": actual_dates.iloc[index], "value": round(float(actual_values[index]), 2)}
        for index in range(len(actual_values) - history_size, len(actual_values))
    ]

    returns = raw[[f.lower() for f in features]].astype(float).pct_change().dropna().to_numpy()
    if len(returns) < lookback:
        raise ModelNotReady("Not enough return history to build a forecast window.")
    window = returns[-lookback:]
    x_mean = bundle["x_mean"]
    x_scale = bundle["x_scale"]
    x_scaled = (window - x_mean) / (x_scale + 1e-8)
    inputs = torch.tensor(x_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred_scaled = bundle["model"](inputs).cpu().numpy().reshape(-1, 1)

    y_mean = bundle["y_mean"]
    y_scale = bundle["y_scale"]
    pred_returns = (pred_scaled[:, 0] * (y_scale[0] + 1e-8)) + y_mean[0]
    pred_returns = np.clip(pred_returns, -0.2, 0.2)  # guardrail against extreme spikes
    forecast_values = last_price * np.cumprod(1 + pred_returns[:horizon])

    if not valid_prices(forecast_values, last_price):
        warning = "Model output looked unrealistic; showing a flat baseline instead."
        forecast_values = np.full(horizon, last_price, dtype=float)
        source = "baseline_fallback"
    else:
        source = "gru_model"

    forecast_dates = future_business_dates(actual_dates.iloc[-1], horizon)
    forecast = [
        {"date": forecast_dates[index], "value": round(float(forecast_values[index]), 2), "day": index + 1}
        for index in range(horizon)
    ]

    rmse = bundle.get("rmse")
    baseline_rmse = bundle.get("baseline_rmse")
    return {
        "source": source,
        "data_source": data_source,
        "warning": warning,
        "rmse": None if rmse is None or not np.isfinite(float(rmse)) else round(float(rmse), 2),
        "baseline_rmse": None if baseline_rmse is None or not np.isfinite(float(baseline_rmse)) else round(float(baseline_rmse), 2),
        "last_actual": round(last_price, 2),
        "history": history,
        "forecast": forecast,
    }


@app.route("/")
def index():
    return render_template("index.html", skin=skin_status(), stock_available=STOCK_MODEL_PATH.exists())


@app.route("/set_language/<lang>")
def set_language(lang):
    if lang in TRANSLATIONS:
        session["lang"] = lang
    target = request.args.get("next", "")
    if not target.startswith("/") or target.startswith("//"):
        target = url_for("index")
    return redirect(target)


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "skin": skin_status(),
        "stock": {
            "available": STOCK_MODEL_PATH.exists(),
            "model": STOCK_MODEL_PATH.name,
        },
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"error": "No file provided."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use PNG, JPG or WEBP."}), 400
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(file.read()))).convert("RGB")
    except Exception:
        return jsonify({"error": "The file could not be read as an image."}), 400

    bundle = get_skin_bundle()
    tensor = bundle["transform"](image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probabilities = torch.softmax(bundle["model"](tensor), dim=1)[0].detach().cpu().numpy()
    index = int(np.argmax(probabilities))
    return jsonify({
        "class": bundle["classes"][index],
        "confidence": round(float(probabilities[index]), 4),
        "probabilities": {
            name: round(float(value), 4) for name, value in zip(bundle["classes"], probabilities)
        },
        "model": bundle["path"],
        "arch": bundle["arch"],
        "arch_label": bundle.get("arch_label", format_arch_name(bundle["arch"])),
        "val_f1": bundle["val_f1"],
        "filename": file.filename,
    })


@app.route("/api/forecast")
def forecast():
    return jsonify(forecast_payload())


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("FLASK_DEBUG") == "1")
