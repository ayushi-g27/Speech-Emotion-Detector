from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODELS_DIR
from src.feature_extraction import extract_mfcc_features


MODEL_PATH = MODELS_DIR / "random_forest_emotion.joblib"


@lru_cache(maxsize=1)
def load_baseline_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Baseline model not found at {MODEL_PATH}. Run `python3 -m src.train_baseline` first."
        )
    return joblib.load(MODEL_PATH)


def predict_baseline_emotion(file_path: str | Path) -> tuple[str, pd.DataFrame]:
    model = load_baseline_model()
    features = extract_mfcc_features(file_path)
    feature_frame = pd.DataFrame([features], columns=[f"mfcc_{index + 1}" for index in range(len(features))])

    probabilities = model.predict_proba(feature_frame)[0]
    labels = model.classes_
    predicted_label = model.predict(feature_frame)[0]

    results = (
        pd.DataFrame({"emotion": labels, "score": probabilities})
        .sort_values("score", ascending=False)
        .reset_index(drop=True)
    )

    return predicted_label, results
