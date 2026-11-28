#!/usr/bin/env python3
"""Real-time (or headless-stub) deception demo — replaces legacy Testing.py patterns.

Architecture:
  vision worker  → frame queue → MediaPipe features → p_vision
  speech worker  → audio queue → speech features (+ optional ASR later) → p_speech
  text path      → official/demo transcript → p_text
  fusion         → logistic stacking → Truth / Lie / Uncertain

Portable paths via config / env (DDUMA_ROOT). Thread-safe queues; no bare globals.
On headless VMs, mic/cam are stubbed but the queue + scoring structure is real.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.common import load_config  # noqa: E402
from runtime.pipeline import ScoreThenFusePipeline  # noqa: E402


class VisionWorker(threading.Thread):
    def __init__(self, frame_q: queue.Queue, stop_event: threading.Event, stub: bool, camera_index: int = 0):
        super().__init__(daemon=True, name="vision-worker")
        self.frame_q = frame_q
        self.stop_event = stop_event
        self.stub = stub
        self.camera_index = camera_index

    def run(self) -> None:
        if self.stub:
            while not self.stop_event.is_set():
                # Synthetic empty frame marker — pipeline handles no-face
                self.frame_q.put({"t": time.time(), "frame": None, "stub": True})
                time.sleep(0.2)
            return
        try:
            import cv2
        except ImportError:
            print("OpenCV missing; falling back to stub vision")
            self.stub = True
            return self.run()
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print("Camera not available; vision worker stubbing")
            self.stub = True
            cap.release()
            return self.run()
        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                try:
                    self.frame_q.put_nowait({"t": time.time(), "frame": frame, "stub": False})
                except queue.Full:
                    pass
        finally:
            cap.release()


class SpeechWorker(threading.Thread):
    def __init__(self, audio_q: queue.Queue, stop_event: threading.Event, stub: bool, target_sr: int = 16000):
        super().__init__(daemon=True, name="speech-worker")
        self.audio_q = audio_q
        self.stop_event = stop_event
        self.stub = stub
        self.target_sr = target_sr

    def run(self) -> None:
        if self.stub:
            while not self.stop_event.is_set():
                # Silence buffer
                y = np.zeros(self.target_sr, dtype=np.float32)
                self.audio_q.put({"t": time.time(), "y": y, "sr": self.target_sr, "stub": True, "transcript": None})
                time.sleep(1.0)
            return
        # Live mic path (optional dependency)
        try:
            import speech_recognition as sr
        except ImportError:
            print("speech_recognition not installed; speech worker stubbing")
            self.stub = True
            return self.run()
        recognizer = sr.Recognizer()
        try:
            mic = sr.Microphone(sample_rate=self.target_sr)
        except Exception as e:
            print(f"Microphone unavailable ({e}); speech worker stubbing")
            self.stub = True
            return self.run()
        while not self.stop_event.is_set():
            try:
                with mic as source:
                    audio = recognizer.listen(source, timeout=3, phrase_time_limit=4)
                raw = np.frombuffer(audio.get_raw_data(), dtype=np.int16).astype(np.float32) / 32768.0
                transcript = None
                # ASR pinned for live demo only — failures → text modality unavailable
                try:
                    transcript = recognizer.recognize_google(audio)
                except Exception:
                    transcript = None
                self.audio_q.put(
                    {
                        "t": time.time(),
                        "y": raw,
                        "sr": audio.sample_rate or self.target_sr,
                        "stub": False,
                        "transcript": transcript,
                    }
                )
            except Exception:
                time.sleep(0.2)


def drain_latest(q: queue.Queue, max_items: int = 32) -> list:
    items = []
    while len(items) < max_items:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            break
    return items


def run_demo(cfg: dict, seconds: float, stub: bool, transcript_override: str | None) -> None:
    models = cfg["paths"]["models"]
    pre = cfg["paths"]["preprocessors"]
    pipe = ScoreThenFusePipeline(models, pre)

    frame_q: queue.Queue = queue.Queue(maxsize=64)
    audio_q: queue.Queue = queue.Queue(maxsize=16)
    stop = threading.Event()

    vision = VisionWorker(frame_q, stop, stub=stub)
    speech = SpeechWorker(audio_q, stop, stub=stub, target_sr=int(cfg["speech"]["target_sr"]))
    vision.start()
    speech.start()

    log_path = Path(cfg["paths"]["runtime_log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)

    window_frames: list = []
    latest_audio = None
    latest_transcript = transcript_override
    t_end = time.time() + seconds
    window_id = 0

    print("DDUMA redesign demo running — Ctrl+C to stop" if seconds <= 0 else f"Running for {seconds}s")
    print(f"stub_devices={stub}  tau_truth={pipe.tau_truth:.2f}  tau_lie={pipe.tau_lie:.2f}")

    try:
        while seconds <= 0 or time.time() < t_end:
            for item in drain_latest(frame_q):
                if item.get("frame") is not None:
                    window_frames.append(item["frame"])
                    if len(window_frames) > 48:
                        window_frames = window_frames[-48:]
            for item in drain_latest(audio_q):
                latest_audio = item
                if item.get("transcript"):
                    latest_transcript = item["transcript"]

            frames = list(window_frames)
            audio_y = latest_audio["y"] if latest_audio else None
            audio_sr = latest_audio["sr"] if latest_audio else None
            result = pipe.predict_window(latest_transcript, audio_y, audio_sr, frames)
            result["window_id"] = window_id
            result["ts"] = datetime.now(timezone.utc).isoformat()
            window_id += 1

            line = (
                f"[{result['window_id']:04d}] decision={result['decision']:10s} "
                f"p_fuse={result['p_fuse'] if result['p_fuse'] is not None else float('nan'):.3f} "
                f"p_t={result['p_text']} p_s={result['p_speech']} p_v={result['p_vision']} "
                f"avail={result['available']}"
            )
            print(line)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, default=str) + "\n")

            # Optional OpenCV overlay when not stubbing and display available
            if not stub and frames:
                try:
                    import cv2

                    vis = frames[-1].copy()
                    msg = f"{result['decision']} p={result['p_fuse']:.2f}" if result["p_fuse"] is not None else result["decision"]
                    cv2.putText(vis, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                    cv2.imshow("DDUMA redesign", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except Exception:
                    pass

            time.sleep(float(cfg["runtime"].get("hop_sec", 2.0)))
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        stop.set()
        vision.join(timeout=2)
        speech.join(timeout=2)
        try:
            import cv2

            cv2.destroyAllWindows()
        except Exception:
            pass
        print(f"Wrote log {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DDUMA redesign runtime demo")
    parser.add_argument("--config", default=None)
    parser.add_argument("--seconds", type=float, default=6.0, help="Duration; <=0 runs until Ctrl+C")
    parser.add_argument("--live", action="store_true", help="Try real mic/cam instead of stubs")
    parser.add_argument(
        "--transcript",
        default="No sir I did not. I absolutely did not.",
        help="Demo transcript when ASR is stubbed (train uses official transcripts)",
    )
    parser.add_argument("--clip", default=None, help="Optional video clip to score once offline")
    args = parser.parse_args()

    cfg = load_config(args.config)
    # Allow override of redesign root via env
    root_env = os.environ.get("DDUMA_ROOT")
    if root_env:
        cfg["paths"]["models"] = str(Path(root_env) / "redesign" / "models")
        cfg["paths"]["preprocessors"] = str(Path(root_env) / "redesign" / "preprocessors")

    stub = not args.live
    if args.clip:
        # One-shot offline scoring of a clip (structure proof without devices)
        from features.vision import sample_video_frames

        pipe = ScoreThenFusePipeline(cfg["paths"]["models"], cfg["paths"]["preprocessors"])
        frames = sample_video_frames(args.clip, max_frames=32, frame_stride=4)
        p_vision = pipe.score_vision_frames(frames)
        # Prefer demuxed wav from prepare_data when present
        clip_path = Path(args.clip)
        wav_guess = Path(cfg["paths"]["feature_cache"]).parent / "audio" / f"{clip_path.stem}.wav"
        audio_path = str(wav_guess) if wav_guess.exists() else args.clip
        p_speech = pipe.score_speech(audio_path=audio_path, transcript=args.transcript)
        p_text = pipe.score_text(args.transcript)
        decision = pipe.fuse(p_text, p_speech, p_vision)
        print(json.dumps(decision.__dict__, indent=2))
        return

    run_demo(cfg, seconds=args.seconds, stub=stub, transcript_override=args.transcript)


if __name__ == "__main__":
    main()
