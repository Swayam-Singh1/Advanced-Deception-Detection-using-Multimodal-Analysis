#!/usr/bin/env python3
"""Offline feature cache for speech + vision (text vectorizer fit happens in train)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.common import ensure_dirs, load_config, read_jsonl  # noqa: E402
from features.speech import SPEECH_FEATURE_NAMES, extract_speech_features  # noqa: E402
from features.vision import VISION_FEATURE_NAMES, VisionSession, extract_vision_features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--skip-vision", action="store_true")
    parser.add_argument("--skip-speech", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for smoke tests")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    samples = read_jsonl(cfg["paths"]["canonical_jsonl"])
    if args.limit:
        samples = samples[: args.limit]

    cache_dir = Path(cfg["paths"]["feature_cache"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    speech_rows = []
    vision_rows = []
    ids = []
    labels = []
    splits = []

    vcfg = cfg["vision"]
    scfg = cfg["speech"]

    vision_session = None if args.skip_vision else VisionSession(use_hands=True)
    try:
        for row in tqdm(samples, desc="extract"):
            sid = row["sample_id"]
            ids.append(sid)
            labels.append(row["label"])
            splits.append(row["split"])

            if not args.skip_speech:
                audio = row.get("audio_path")
                if not audio or not Path(audio).exists():
                    speech_rows.append(np.zeros(len(SPEECH_FEATURE_NAMES), dtype=np.float32))
                else:
                    speech_rows.append(
                        extract_speech_features(
                            audio_path=audio,
                            target_sr=int(scfg.get("target_sr", 16000)),
                            transcript=row.get("transcript"),
                        )
                    )

            if not args.skip_vision:
                vision_rows.append(
                    extract_vision_features(
                        row["video_path"],
                        max_frames=int(vcfg.get("max_frames", 48)),
                        frame_stride=int(vcfg.get("frame_stride", 3)),
                        use_hands=True,
                        session=vision_session,
                    )
                )
    finally:
        if vision_session is not None:
            vision_session.close()

    meta = {"sample_id": np.array(ids), "label": np.array(labels), "split": np.array(splits)}
    np.savez_compressed(cache_dir / "meta.npz", **meta)

    if not args.skip_speech:
        X_speech = np.vstack(speech_rows)
        np.savez_compressed(
            cache_dir / "speech.npz",
            X=X_speech,
            feature_names=np.array(SPEECH_FEATURE_NAMES),
            sample_id=np.array(ids),
        )
        print(f"speech features: {X_speech.shape} -> {cache_dir / 'speech.npz'}")

    if not args.skip_vision:
        X_vision = np.vstack(vision_rows)
        np.savez_compressed(
            cache_dir / "vision.npz",
            X=X_vision,
            feature_names=np.array(VISION_FEATURE_NAMES),
            sample_id=np.array(ids),
        )
        print(f"vision features: {X_vision.shape} -> {cache_dir / 'vision.npz'}")


if __name__ == "__main__":
    main()
