from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def visualize_audio(file_path: str, save_path: str | None = None) -> None:
    y, sr = librosa.load(file_path, sr=None)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    librosa.display.waveshow(y, sr=sr, ax=axes[0])
    axes[0].set_title("Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    spectrogram = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    image = librosa.display.specshow(spectrogram, sr=sr, x_axis="time", y_axis="log", ax=axes[1])
    axes[1].set_title("Log-frequency Spectrogram")
    fig.colorbar(image, ax=axes[1], format="%+2.0f dB")

    plt.tight_layout()

    if save_path:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        print(f"Saved visualization to: {output_path}")

    print(f"Loaded {file_path}")
    print(f"Sample rate: {sr} Hz")
    print(f"Duration: {len(y) / sr:.2f} seconds")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize a speech audio file.")
    parser.add_argument("--file", required=True, help="Path to a WAV file.")
    parser.add_argument("--save", help="Optional path to save the figure as an image.")
    args = parser.parse_args()

    visualize_audio(args.file, save_path=args.save)
