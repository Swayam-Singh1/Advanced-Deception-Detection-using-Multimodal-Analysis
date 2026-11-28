#!/usr/bin/env python3
"""Build canonical samples + frozen stratified splits for Real-life Trial.

Usage (from repo root):
  python redesign/scripts/prepare_data.py
  python redesign/scripts/prepare_data.py --config redesign/config/default.yaml
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Allow `python redesign/scripts/prepare_data.py` without install
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.common import ensure_dirs, load_config, write_json, write_jsonl  # noqa: E402


def _ffprobe_duration(path: Path) -> float | None:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            text=True,
        ).strip()
        return float(out)
    except Exception:
        return None


def _extract_audio(video: Path, audio_out: Path) -> bool:
    audio_out.parent.mkdir(parents=True, exist_ok=True)
    if audio_out.exists() and audio_out.stat().st_size > 0:
        return True
    try:
        subprocess.check_call(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                str(audio_out),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return audio_out.exists() and audio_out.stat().st_size > 0
    except Exception:
        return False


def discover_samples(raw_root: Path) -> tuple[list[dict], list[dict]]:
    clips_root = raw_root / "Clips"
    tx_root = raw_root / "Transcription"
    samples: list[dict] = []
    exclusions: list[dict] = []

    for label_name, label in (("Deceptive", 1), ("Truthful", 0)):
        clip_dir = clips_root / label_name
        tx_dir = tx_root / label_name
        if not clip_dir.is_dir():
            continue
        for video in sorted(clip_dir.glob("*.mp4")):
            sample_id = video.stem
            transcript_path = tx_dir / f"{sample_id}.txt"
            row = {
                "sample_id": sample_id,
                "video_path": str(video.resolve()),
                "transcript_path": str(transcript_path.resolve()) if transcript_path.exists() else None,
                "label": label,
                "label_name": "deceptive" if label == 1 else "truthful",
                "speaker_id": None,
                "source": "real-life-trial",
                "gender": None,
            }
            if not transcript_path.exists():
                exclusions.append({"sample_id": sample_id, "reason": "missing_transcript"})
                continue
            transcript = transcript_path.read_text(encoding="utf-8", errors="replace").strip()
            if not transcript:
                exclusions.append({"sample_id": sample_id, "reason": "empty_transcript"})
                continue
            row["transcript"] = transcript
            duration = _ffprobe_duration(video)
            row["duration_sec"] = duration
            samples.append(row)
    return samples, exclusions


def assign_splits(
    samples: list[dict],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict:
    ids = np.array([s["sample_id"] for s in samples])
    labels = np.array([s["label"] for s in samples])
    # First carve test, then val from remainder — stratified by label
    ids_trainval, ids_test, y_trainval, _ = train_test_split(
        ids,
        labels,
        test_size=test_ratio,
        random_state=seed,
        stratify=labels,
    )
    relative_val = val_ratio / (train_ratio + val_ratio)
    ids_train, ids_val, _, _ = train_test_split(
        ids_trainval,
        y_trainval,
        test_size=relative_val,
        random_state=seed,
        stratify=y_trainval,
    )
    return {
        "seed": seed,
        "strategy": "stratified_label",
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "note": "Real-life Trial release has no speaker IDs; splits are label-stratified only.",
        "train": sorted(ids_train.tolist()),
        "val": sorted(ids_val.tolist()),
        "test": sorted(ids_test.tolist()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Real-life Trial canonical data + splits")
    parser.add_argument("--config", default=None)
    parser.add_argument("--skip-audio", action="store_true", help="Skip ffmpeg demux (paths only)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    raw_root = Path(cfg["paths"]["raw_root"])
    if not raw_root.is_dir():
        raise SystemExit(
            f"Raw dataset not found at {raw_root}. "
            "Download RealLifeDeceptionDetection.2016.zip from Mihalcea downloads "
            "and extract under data/real-life-trial/."
        )

    samples, exclusions = discover_samples(raw_root)
    audio_dir = Path(cfg["paths"]["feature_cache"]).parent / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    kept: list[dict] = []
    for row in samples:
        video = Path(row["video_path"])
        audio_path = audio_dir / f"{row['sample_id']}.wav"
        if args.skip_audio:
            row["audio_path"] = None
            kept.append(row)
            continue
        ok = _extract_audio(video, audio_path)
        if not ok:
            exclusions.append({"sample_id": row["sample_id"], "reason": "audio_extract_failed"})
            continue
        row["audio_path"] = str(audio_path.resolve())
        kept.append(row)

    splits = assign_splits(
        kept,
        train_ratio=float(cfg["splits"]["train"]),
        val_ratio=float(cfg["splits"]["val"]),
        test_ratio=float(cfg["splits"]["test"]),
        seed=int(cfg["seed"]),
    )
    split_of = {}
    for sp in ("train", "val", "test"):
        for sid in splits[sp]:
            split_of[sid] = sp
    for row in kept:
        row["split"] = split_of[row["sample_id"]]

    # Write artifacts
    write_jsonl(cfg["paths"]["canonical_jsonl"], kept)
    df = pd.DataFrame(kept)
    # Prefer parquet if engine available; always write CSV fallback
    parquet_path = Path(cfg["paths"]["canonical_parquet"])
    try:
        df.to_parquet(parquet_path, index=False)
    except Exception:
        csv_fallback = parquet_path.with_suffix(".csv")
        df.to_csv(csv_fallback, index=False)
        print(f"parquet unavailable; wrote {csv_fallback}")
    write_json(cfg["paths"]["splits"], splits)
    write_json(cfg["paths"]["exclusions"], {"excluded": exclusions, "n_excluded": len(exclusions)})

    # Gesture CSV copy note (optional)
    gesture_src = raw_root / "Annotation" / "All_Gestures_Deceptive and Truthful.csv"
    if gesture_src.exists():
        dest = Path(cfg["paths"]["canonical_jsonl"]).parent / "gestures_reference.csv"
        dest.write_bytes(gesture_src.read_bytes())

    n_lie = sum(1 for r in kept if r["label"] == 1)
    n_truth = sum(1 for r in kept if r["label"] == 0)
    print(f"Kept {len(kept)} samples (deceptive={n_lie}, truthful={n_truth}); excluded={len(exclusions)}")
    print(f"Splits: train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
    print(f"Wrote {cfg['paths']['canonical_jsonl']}")
    print(f"Wrote {cfg['paths']['splits']}")


if __name__ == "__main__":
    main()
