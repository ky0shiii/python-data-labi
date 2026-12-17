from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
INTERIM = ROOT / "data/interim"
PROCESSED = ROOT / "data/processed"
CLEAN = PROCESSED / "clean.parquet"
FEATURES = PROCESSED / "features.parquet"
PLOTS = ROOT / "plots"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
for folder in [INTERIM, PROCESSED, PLOTS, RESULTS, MODELS, LOGS, ROOT / "docs"]:
    folder.mkdir(parents=True, exist_ok=True)

MAPS = {"ghi": "ghi_solar_radiation_global.csv",
        "wind_speed_100m": "wind_speed_100m_global.csv"}
FIELDS = ["EVENT_ID", "BEGIN_YEARMONTH", "BEGIN_DAY", "BEGIN_LAT",
          "BEGIN_LON", "EVENT_TYPE", "EVENT_NARRATIVE", "EPISODE_NARRATIVE"]
TYPES = {"event_id": "int32", "latitude": "float64", "longitude": "float64",
         "ghi": "float32", "wind_speed_100m": "float32",
         "cell": "Int32", "event_type": "category", "text": "string[pyarrow]"}
SEED = 42
