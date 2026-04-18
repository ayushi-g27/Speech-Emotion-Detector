from __future__ import annotations

from functools import lru_cache
import os

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import librosa
from transformers import pipeline

from src.config import HF_MODEL_NAME


@lru_cache(maxsize=1)
def get_classifier():
    return pipeline("audio-classification", model=HF_MODEL_NAME)


def predict_emotion(file_path: str) -> dict[str, float]:
    classifier = get_classifier()
    audio_array, sample_rate = librosa.load(file_path, sr=16000)
    predictions = classifier({"array": audio_array, "sampling_rate": sample_rate})
    return {item["label"]: float(item["score"]) for item in predictions}


def main(file_path: str) -> None:
    predictions = predict_emotion(file_path)
    for label, score in predictions.items():
        print(f"{label:<15} {score:.4f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run pretrained speech emotion inference.")
    parser.add_argument("--file", required=True, help="Path to a WAV file.")
    args = parser.parse_args()

    main(args.file)
