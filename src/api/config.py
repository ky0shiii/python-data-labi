import os
from pathlib import Path
from src.config import FEATURES, MODELS


def paths():
    return (Path(os.getenv("FEATURES_PATH", FEATURES)),
            Path(os.getenv("MODEL_PATH", MODELS / "classifier.joblib")),
            Path(os.getenv("IMPORTANCE_PATH", MODELS / "importance.json")))
