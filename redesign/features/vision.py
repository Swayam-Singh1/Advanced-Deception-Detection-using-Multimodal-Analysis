"""Vision / behavior features via MediaPipe FaceMesh (+ Hands).

Same functions are used offline (video files) and in the live demo (webcam frames)
so train and serve stay aligned. Gender is intentionally omitted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import mediapipe as mp
import numpy as np

VISION_FEATURE_NAMES: list[str] = [
    "ear_mean",
    "ear_std",
    "blink_rate",
    "mouth_open_mean",
    "mouth_open_std",
    "head_pitch_proxy_mean",
    "head_pitch_proxy_std",
    "gaze_x_mean",
    "gaze_x_std",
    "eyebrow_lift_mean",
    "hand_activity",
    "face_detect_rate",
]

# Landmark indices (MediaPipe FaceMesh)
_LEFT_EYE = [33, 160, 158, 133, 153, 144]
_RIGHT_EYE = [362, 385, 387, 263, 373, 380]
_MOUTH = (13, 14)
_FACE_WIDTH = (234, 454)
_NOSE = 1
_FOREHEAD = 10
_BROW = (70, 300)
_EAR_BLINK_THR = 0.18


def eye_aspect_ratio(eye_pts: np.ndarray) -> float:
    """EAR from 6 eye landmarks (matches legacy Testing.py geometry)."""
    return float(
        np.linalg.norm(eye_pts[1] - eye_pts[5])
        / (2.0 * np.linalg.norm(eye_pts[0] - eye_pts[3]) + 1e-6)
    )


def _frame_face_features(lm: np.ndarray) -> dict[str, float]:
    face_width = float(np.linalg.norm(lm[_FACE_WIDTH[0]] - lm[_FACE_WIDTH[1]])) + 1e-6
    mouth_open = float(np.linalg.norm(lm[_MOUTH[0]] - lm[_MOUTH[1]]) / face_width)
    eyebrow_lift = float(np.linalg.norm(lm[_BROW[0]] - lm[_BROW[1]]) / face_width)
    head_pitch = float((lm[_FOREHEAD][1] - lm[_NOSE][1]) / face_width)
    gaze_x = float(lm[_NOSE][0])
    ear_l = eye_aspect_ratio(lm[_LEFT_EYE])
    ear_r = eye_aspect_ratio(lm[_RIGHT_EYE])
    ear = 0.5 * (ear_l + ear_r)
    return {
        "ear": ear,
        "mouth_open": mouth_open,
        "head_pitch": head_pitch,
        "gaze_x": gaze_x,
        "eyebrow_lift": eyebrow_lift,
        "blink": 1.0 if ear < _EAR_BLINK_THR else 0.0,
    }


class VisionSession:
    """Reusable MediaPipe FaceMesh (+ Hands) session for batch extraction."""

    def __init__(self, use_hands: bool = True):
        self.use_hands = use_hands
        self.mp_face = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
        )
        self.mp_hands = None
        if use_hands:
            self.mp_hands = mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=2,
                min_detection_confidence=0.5,
            )

    def close(self) -> None:
        self.mp_face.close()
        if self.mp_hands is not None:
            self.mp_hands.close()

    def __enter__(self) -> "VisionSession":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def extract_from_frames(self, frames_bgr: Sequence[np.ndarray]) -> np.ndarray:
        if not frames_bgr:
            return np.zeros(len(VISION_FEATURE_NAMES), dtype=np.float32)

        ears, mouths, pitches, gazes, brows, blinks = [], [], [], [], [], []
        hand_hits = 0
        face_hits = 0
        n = len(frames_bgr)

        for frame in frames_bgr:
            if frame is None or frame.size == 0:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Downscale large frames for speed (landmarks are normalized)
            h, w = rgb.shape[:2]
            if max(h, w) > 640:
                scale = 640.0 / float(max(h, w))
                rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)))
            face_res = self.mp_face.process(rgb)
            if face_res.multi_face_landmarks:
                face_hits += 1
                face = face_res.multi_face_landmarks[0]
                lm = np.array([[p.x, p.y, p.z] for p in face.landmark], dtype=np.float32)
                f = _frame_face_features(lm)
                ears.append(f["ear"])
                mouths.append(f["mouth_open"])
                pitches.append(f["head_pitch"])
                gazes.append(f["gaze_x"])
                brows.append(f["eyebrow_lift"])
                blinks.append(f["blink"])
            if self.mp_hands is not None:
                hand_res = self.mp_hands.process(rgb)
                if hand_res.multi_hand_landmarks:
                    hand_hits += 1

        def _ms(arr: list[float]) -> tuple[float, float]:
            if not arr:
                return 0.0, 0.0
            a = np.asarray(arr, dtype=np.float32)
            return float(np.mean(a)), float(np.std(a))

        ear_mean, ear_std = _ms(ears)
        mouth_mean, mouth_std = _ms(mouths)
        pitch_mean, pitch_std = _ms(pitches)
        gaze_mean, gaze_std = _ms(gazes)
        brow_mean, _ = _ms(brows)
        blink_rate = float(np.mean(blinks)) if blinks else 0.0
        hand_activity = float(hand_hits) / float(max(n, 1))
        face_detect_rate = float(face_hits) / float(max(n, 1))

        feats = np.asarray(
            [
                ear_mean,
                ear_std,
                blink_rate,
                mouth_mean,
                mouth_std,
                pitch_mean,
                pitch_std,
                gaze_mean,
                gaze_std,
                brow_mean,
                hand_activity,
                face_detect_rate,
            ],
            dtype=np.float32,
        )
        assert feats.shape[0] == len(VISION_FEATURE_NAMES)
        return feats


def extract_vision_features_from_frames(
    frames_bgr: Sequence[np.ndarray],
    use_hands: bool = True,
    session: VisionSession | None = None,
) -> np.ndarray:
    """Aggregate MediaPipe landmarks over a list of BGR frames → fixed feature vector."""
    if session is not None:
        return session.extract_from_frames(frames_bgr)
    with VisionSession(use_hands=use_hands) as sess:
        return sess.extract_from_frames(frames_bgr)


def sample_video_frames(
    video_path: str | Path,
    max_frames: int = 48,
    frame_stride: int = 3,
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    idx = 0
    try:
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % max(frame_stride, 1) == 0:
                frames.append(frame)
            idx += 1
    finally:
        cap.release()
    return frames


def extract_vision_features(
    video_path: str | Path,
    max_frames: int = 48,
    frame_stride: int = 3,
    use_hands: bool = True,
    session: VisionSession | None = None,
) -> np.ndarray:
    frames = sample_video_frames(video_path, max_frames=max_frames, frame_stride=frame_stride)
    return extract_vision_features_from_frames(frames, use_hands=use_hands, session=session)
