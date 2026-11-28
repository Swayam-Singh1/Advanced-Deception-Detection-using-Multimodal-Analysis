"""Score-then-fuse inference helpers shared by demo and batch scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from features.text import TextFeatureExtractor, clean_transcript
from features.speech import extract_speech_features
from features.vision import extract_vision_features_from_frames


@dataclass
class FusionDecision:
    p_text: float | None
    p_speech: float | None
    p_vision: float | None
    p_fuse: float | None
    label: str  # Truth / Lie / Uncertain / Insufficient
    available: dict[str, bool]


class ScoreThenFusePipeline:
    def __init__(self, models_dir: str | Path, preprocessors_dir: str | Path):
        models_dir = Path(models_dir)
        preprocessors_dir = Path(preprocessors_dir)
        self.text_extractor = TextFeatureExtractor.load(str(preprocessors_dir / "text_tfidf.joblib"))
        self.text_model = joblib.load(models_dir / "text_scorer.joblib")["model"]
        self.speech_art = joblib.load(models_dir / "speech_scorer.joblib")
        self.vision_art = joblib.load(models_dir / "vision_scorer.joblib")
        self.fusion_art = joblib.load(models_dir / "fusion.joblib")
        self.fusion = self.fusion_art["fusion"]
        self.tau_truth = float(self.fusion_art["tau_truth"])
        self.tau_lie = float(self.fusion_art["tau_lie"])
        self.forced_threshold = float(self.fusion_art.get("forced_threshold", 0.5))
        self.modalities = list(self.fusion_art["modalities"])

    def _tabular_proba(self, art: dict, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64).reshape(1, -1)
        model = art.get("model") or art["pipeline"]
        return float(model.predict_proba(x)[0, 1])

    def score_text(self, transcript: str | None) -> float | None:
        if not transcript or not clean_transcript(transcript):
            return None
        X = self.text_extractor.transform([transcript])
        return float(self.text_model.predict_proba(X)[0, 1])

    def score_speech(
        self,
        audio_path: str | None = None,
        y: np.ndarray | None = None,
        sr: int | None = None,
        transcript: str | None = None,
    ) -> float | None:
        if audio_path is None and y is None:
            return None
        feats = extract_speech_features(audio_path=audio_path, y=y, sr=sr, transcript=transcript)
        return self._tabular_proba(self.speech_art, feats)

    def score_vision_frames(self, frames_bgr: list) -> float | None:
        if not frames_bgr:
            return None
        feats = extract_vision_features_from_frames(frames_bgr, use_hands=True)
        # If no face ever seen, face_detect_rate==0 → still return a score but caller may flag
        return self._tabular_proba(self.vision_art, feats)

    def fuse(
        self,
        p_text: float | None,
        p_speech: float | None,
        p_vision: float | None,
    ) -> FusionDecision:
        available = {
            "text": p_text is not None,
            "speech": p_speech is not None,
            "vision": p_vision is not None,
        }
        if sum(available.values()) == 0:
            return FusionDecision(None, None, None, None, "Insufficient", available)

        # Missing modality → use 0.5 neutral prior for stacking input
        x = np.array(
            [
                [
                    0.5 if p_text is None else p_text,
                    0.5 if p_speech is None else p_speech,
                    0.5 if p_vision is None else p_vision,
                ]
            ],
            dtype=np.float64,
        )
        p_fuse = float(self.fusion.predict_proba(x)[0, 1])
        if p_fuse >= self.tau_lie:
            label = "Lie"
        elif p_fuse <= self.tau_truth:
            label = "Truth"
        else:
            label = "Uncertain"
        return FusionDecision(p_text, p_speech, p_vision, p_fuse, label, available)

    def predict_window(
        self,
        transcript: str | None,
        audio_y: np.ndarray | None,
        audio_sr: int | None,
        frames_bgr: list | None,
    ) -> dict[str, Any]:
        p_text = self.score_text(transcript)
        p_speech = self.score_speech(y=audio_y, sr=audio_sr, transcript=transcript)
        p_vision = self.score_vision_frames(frames_bgr or [])
        decision = self.fuse(p_text, p_speech, p_vision)
        return {
            "p_text": decision.p_text,
            "p_speech": decision.p_speech,
            "p_vision": decision.p_vision,
            "p_fuse": decision.p_fuse,
            "decision": decision.label,
            "available": decision.available,
            "tau_truth": self.tau_truth,
            "tau_lie": self.tau_lie,
            "transcript": transcript,
        }
