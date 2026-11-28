"""Speech features from clip audio — identical recipe for offline train and live mic buffers."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import librosa
import numpy as np

from .text import filler_rate


def _load_mono(path: str | Path, target_sr: int) -> tuple[np.ndarray, int]:
    """Load audio from wav/flac or demux via ffmpeg for mp4/containers."""
    path = Path(path)
    try:
        y, sr = librosa.load(str(path), sr=target_sr, mono=True)
        return y, int(sr)
    except Exception:
        pass
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        subprocess.check_call(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(target_sr),
                "-ac",
                "1",
                tmp.name,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        y, sr = librosa.load(tmp.name, sr=target_sr, mono=True)
        return y, int(sr)

SPEECH_FEATURE_NAMES: list[str] = [
    "rms_mean",
    "rms_std",
    "zcr_mean",
    "pitch_mean",
    "pitch_std",
    "pitch_range",
    "spectral_centroid_mean",
    "spectral_bandwidth_mean",
    "speaking_rate_proxy",
    "pause_ratio",
    "filler_rate",
]


def _safe_stats(x: np.ndarray) -> tuple[float, float, float]:
    if x.size == 0 or np.all(~np.isfinite(x)):
        return 0.0, 0.0, 0.0
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, 0.0, 0.0
    return float(np.mean(x)), float(np.std(x)), float(np.ptp(x))


def extract_speech_features(
    audio_path: str | Path | None = None,
    y: np.ndarray | None = None,
    sr: int | None = None,
    target_sr: int = 16000,
    transcript: str | None = None,
) -> np.ndarray:
    """Return fixed-length speech feature vector (len = len(SPEECH_FEATURE_NAMES)).

    Pass either ``audio_path`` or waveform ``y`` (+ optional ``sr``).
    ``filler_rate`` uses transcript when provided; otherwise 0.0 (audio-only path).
    """
    if y is None:
        if audio_path is None:
            raise ValueError("Provide audio_path or waveform y")
        y, sr = _load_mono(audio_path, target_sr)
    else:
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if sr is None:
            sr = target_sr
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            sr = target_sr

    if y.size < max(sr // 10, 1):
        return np.zeros(len(SPEECH_FEATURE_NAMES), dtype=np.float32)

    rms = librosa.feature.rms(y=y).flatten()
    zcr = librosa.feature.zero_crossing_rate(y).flatten()
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr).flatten()
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr).flatten()

    # Pitch via piptrack → max-mag bin per frame
    pitches, mags = librosa.piptrack(y=y, sr=sr, fmin=50.0, fmax=400.0)
    pitch_vals = []
    for t in range(pitches.shape[1]):
        idx = int(np.argmax(mags[:, t]))
        p = float(pitches[idx, t])
        if p > 0:
            pitch_vals.append(p)
    pitch_arr = np.asarray(pitch_vals, dtype=np.float32)

    rms_mean, rms_std, _ = _safe_stats(rms)
    zcr_mean, _, _ = _safe_stats(zcr)
    pitch_mean, pitch_std, pitch_range = _safe_stats(pitch_arr)
    cent_mean, _, _ = _safe_stats(centroid)
    bw_mean, _, _ = _safe_stats(bandwidth)

    # Pause ratio: fraction of frames below RMS threshold
    thr = 0.02 * (float(np.max(rms)) + 1e-8)
    pause_ratio = float(np.mean(rms < thr)) if rms.size else 0.0

    # Speaking-rate proxy: voiced pitch frames per second
    duration = max(float(y.size) / float(sr), 1e-6)
    speaking_rate_proxy = float(len(pitch_vals)) / duration

    fr = filler_rate(transcript) if transcript else 0.0

    feats = np.asarray(
        [
            rms_mean,
            rms_std,
            zcr_mean,
            pitch_mean,
            pitch_std,
            pitch_range,
            cent_mean,
            bw_mean,
            speaking_rate_proxy,
            pause_ratio,
            fr,
        ],
        dtype=np.float32,
    )
    assert feats.shape[0] == len(SPEECH_FEATURE_NAMES)
    return feats


def extract_speech_features_batch(
    audio_paths: Sequence[str | Path],
    transcripts: Sequence[str | None] | None = None,
    target_sr: int = 16000,
) -> np.ndarray:
    rows = []
    for i, path in enumerate(audio_paths):
        tr = transcripts[i] if transcripts is not None else None
        rows.append(extract_speech_features(audio_path=path, target_sr=target_sr, transcript=tr))
    return np.vstack(rows)
