import json
import joblib
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier
from src.features import make_features, aggregates

# Эталонный запрос основан на событии NOAA 929077.
VALID = {"latitude": 29.4, "longitude": -95.43, "wind_speed_100m": 6.239376,
         "date": "2021-01-06", "event_type": "hail",
         "text": "Severe hail (1 in.) was observed by a member of the public as a squall line moved through Brazoria County."}


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    # Изолированные контрольные примеры нужны только для проверки маршрутов.
    rows = []
    for i in range(80):
        sample = VALID.copy()
        sample["latitude"] += i / 10
        rows.append(sample)
    df = pd.DataFrame(rows)
    x = make_features(df, aggregates(df))
    model = DecisionTreeClassifier(max_depth=2, random_state=42)
    model.fit(x.drop(columns="event_type"), (df.latitude > 33).astype(int))
    x["ghi"] = 4.0
    x.to_parquet(tmp_path / "test.parquet")
    joblib.dump(model, tmp_path / "test.joblib")
    top = [{"feature": c, "importance": float(v)}
           for c, v in zip(model.feature_names_in_[:10], model.feature_importances_[:10])]
    (tmp_path / "test.json").write_text(json.dumps(top), encoding="utf-8")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "test.joblib"))
    monkeypatch.setenv("FEATURES_PATH", str(tmp_path / "test.parquet"))
    monkeypatch.setenv("IMPORTANCE_PATH", str(tmp_path / "test.json"))
    return tmp_path

