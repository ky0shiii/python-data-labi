import json
import logging
import joblib
import pandas as pd
from src.api.config import paths
from src.features import make_features

VERSION = "ghi-1.0"
data = pd.DataFrame()
model = None
top = []
lookup = None


def load():
    global data, model, top, lookup
    data, model, top, lookup = pd.DataFrame(), None, [], None
    features, weights, importance = paths()
    if features.exists():
        data = pd.read_parquet(features)
        lookup = data.groupby("event_type", observed=True)[["group_size", "wind_median"]].first()
    if importance.exists():
        top = json.loads(importance.read_text(encoding="utf-8"))
    if weights.exists():
        model = joblib.load(weights)
    else:
        logging.warning("Файл модели отсутствует")


def ready():
    return model is not None and not data.empty


def health():
    return {"status": "ok" if ready() else "degraded", "model_loaded": model is not None,
            "rows": len(data), "model_version": VERSION}


def group_stats(name):
    if data.empty:
        return None
    values = data.loc[data.event_type == name, "ghi"].astype(float)
    if values.empty:
        return None
    return {"count": len(values), "median": values.median(), "mean": values.mean(),
            "missing_share": values.isna().mean()}


def predict(item):
    raw = pd.DataFrame([item.model_dump()])
    x = make_features(raw, lookup)
    x = x[list(model.feature_names_in_)]
    prob = model.predict_proba(x)[0]
    return {"prediction": int(model.classes_[prob.argmax()]),
            "probabilities": {str(k): float(v) for k, v in zip(model.classes_, prob)},
            "model_version": VERSION}
