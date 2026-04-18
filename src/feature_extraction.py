from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.fftpack import dct
from scipy.signal import resample_poly

from src.data_utils import collect_ravdess_metadata


def _load_audio(file_path: str | Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(str(file_path))

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    if target_sr is not None and sample_rate != target_sr:
        audio = resample_poly(audio, target_sr, sample_rate).astype(np.float32)
        sample_rate = target_sr

    return audio, sample_rate


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595 * np.log10(1 + hz / 700)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700 * (10 ** (mel / 2595) - 1)


def _mel_filter_bank(sample_rate: int, n_fft: int, n_filters: int) -> np.ndarray:
    low_mel = _hz_to_mel(np.array([0.0]))[0]
    high_mel = _hz_to_mel(np.array([sample_rate / 2]))[0]
    mel_points = np.linspace(low_mel, high_mel, n_filters + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    filters = np.zeros((n_filters, n_fft // 2 + 1))

    for index in range(1, n_filters + 1):
        left = bins[index - 1]
        center = bins[index]
        right = bins[index + 1]

        if center == left:
            center += 1
        if right == center:
            right += 1

        for bin_index in range(left, min(center, filters.shape[1])):
            filters[index - 1, bin_index] = (bin_index - left) / (center - left)

        for bin_index in range(center, min(right, filters.shape[1])):
            filters[index - 1, bin_index] = (right - bin_index) / (right - center)

    return filters


def extract_mfcc_features(
    file_path: str | Path,
    n_mfcc: int = 40,
    frame_length: float = 0.025,
    frame_step: float = 0.01,
    n_fft: int = 512,
    n_filters: int = 40,
) -> np.ndarray:
    signal, sample_rate = _load_audio(file_path)

    emphasized = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])

    frame_size = int(round(frame_length * sample_rate))
    frame_stride = int(round(frame_step * sample_rate))

    signal_length = len(emphasized)
    if signal_length <= frame_size:
        num_frames = 1
    else:
        num_frames = 1 + int(np.ceil((signal_length - frame_size) / frame_stride))

    pad_length = num_frames * frame_stride + frame_size
    pad_signal = np.append(emphasized, np.zeros(max(0, pad_length - signal_length)))

    indices = (
        np.tile(np.arange(frame_size), (num_frames, 1))
        + np.tile(np.arange(0, num_frames * frame_stride, frame_stride), (frame_size, 1)).T
    )
    frames = pad_signal[indices.astype(np.int32, copy=False)]
    frames *= np.hamming(frame_size)

    magnitude = np.abs(np.fft.rfft(frames, n_fft))
    power = (1.0 / n_fft) * (magnitude**2)

    filter_bank = _mel_filter_bank(sample_rate, n_fft, n_filters)
    mel_energy = np.dot(power, filter_bank.T)
    mel_energy = np.where(mel_energy == 0, np.finfo(float).eps, mel_energy)

    mfcc = dct(np.log(mel_energy), type=2, axis=1, norm="ortho")[:, :n_mfcc]
    return np.mean(mfcc, axis=0)


def build_feature_table() -> pd.DataFrame:
    metadata = collect_ravdess_metadata()
    if metadata.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for row in metadata.itertuples(index=False):
        features = extract_mfcc_features(row.path)
        feature_row = {f"mfcc_{index + 1}": value for index, value in enumerate(features)}
        feature_row["emotion"] = row.emotion
        feature_row["path"] = row.path
        rows.append(feature_row)

    return pd.DataFrame(rows)
