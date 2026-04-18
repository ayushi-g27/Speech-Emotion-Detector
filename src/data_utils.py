from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR, RAVDESS_EMOTIONS


def parse_ravdess_filename(file_path: Path) -> dict[str, str]:
    parts = file_path.stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"Unexpected RAVDESS filename format: {file_path.name}")

    emotion_code = parts[2]

    return {
        "path": str(file_path),
        "modality": parts[0],
        "vocal_channel": parts[1],
        "emotion_code": emotion_code,
        "emotion": RAVDESS_EMOTIONS.get(emotion_code, "unknown"),
        "intensity": parts[3],
        "statement": parts[4],
        "repetition": parts[5],
        "actor": parts[6],
    }


def collect_ravdess_metadata(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    wav_files = sorted(data_dir.rglob("*.wav"))
    if not wav_files:
        return pd.DataFrame()

    rows = [parse_ravdess_filename(file_path) for file_path in wav_files]
    return pd.DataFrame(rows)


def print_dataset_summary(dataframe: pd.DataFrame) -> None:
    if dataframe.empty:
        print("No audio files found. Put the RAVDESS dataset under data/raw/RAVDESS/.")
        return

    print(f"Total audio files: {len(dataframe)}")
    print(f"Unique actors: {dataframe['actor'].nunique()}")
    print("Emotion distribution:")

    distribution = Counter(dataframe["emotion"])
    for emotion, count in sorted(distribution.items()):
        print(f"  {emotion:<10} {count}")


if __name__ == "__main__":
    metadata = collect_ravdess_metadata()
    print_dataset_summary(metadata)
