from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.config import MODELS_DIR, OUTPUTS_DIR, PROCESSED_DATA_DIR
from src.feature_extraction import build_feature_table


def main() -> None:
    feature_table = build_feature_table()
    if feature_table.empty:
        print("No training data found. Download the RAVDESS dataset into data/raw/RAVDESS/.")
        return

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    feature_table.to_csv(PROCESSED_DATA_DIR / "mfcc_features.csv", index=False)

    X = feature_table.drop(columns=["emotion", "path"])
    y = feature_table["emotion"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True)
    matrix = confusion_matrix(y_test, predictions, labels=sorted(y.unique()))

    joblib.dump(model, MODELS_DIR / "random_forest_emotion.joblib")

    with open(OUTPUTS_DIR / "baseline_metrics.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "accuracy": accuracy,
                "classification_report": report,
                "labels": sorted(y.unique()),
                "confusion_matrix": matrix.tolist(),
            },
            file,
            indent=2,
        )

    print(f"Baseline accuracy: {accuracy:.3f}")
    print(pd.DataFrame(matrix, index=sorted(y.unique()), columns=sorted(y.unique())))
    print(f"Saved model to: {MODELS_DIR / 'random_forest_emotion.joblib'}")
    print(f"Saved metrics to: {OUTPUTS_DIR / 'baseline_metrics.json'}")


if __name__ == "__main__":
    main()
