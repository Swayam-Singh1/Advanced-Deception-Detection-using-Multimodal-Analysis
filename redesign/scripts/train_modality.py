#!/usr/bin/env python3
"""Train per-modality scorers (text / speech / vision) with train-only preprocessors + val calibration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.calibration import fit_platt  # noqa: E402
from features.common import ensure_dirs, load_config, read_jsonl, write_json  # noqa: E402
from features.text import TextFeatureExtractor  # noqa: E402


def _metrics(y_true, y_prob, y_pred) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        out["roc_auc"] = None
    try:
        out["pr_auc"] = float(average_precision_score(y_true, y_prob))
    except ValueError:
        out["pr_auc"] = None
    return out


def _split_mask(ids: np.ndarray, split_name: str, splits: dict) -> np.ndarray:
    want = set(splits[split_name])
    return np.array([i in want for i in ids])


def train_text(cfg: dict, samples: list[dict], splits: dict) -> dict:
    texts = {s["sample_id"]: s["transcript"] for s in samples}
    labels = {s["sample_id"]: s["label"] for s in samples}
    train_ids = splits["train"]
    val_ids = splits["val"]

    tcfg = cfg["text"]
    extractor = TextFeatureExtractor(
        max_features=int(tcfg["max_features"]),
        ngram_range=tuple(tcfg["ngram_range"]),
        min_df=int(tcfg["min_df"]),
    )
    X_train = extractor.fit_transform([texts[i] for i in train_ids])
    y_train = np.array([labels[i] for i in train_ids])
    X_val = extractor.transform([texts[i] for i in val_ids])
    y_val = np.array([labels[i] for i in val_ids])

    base = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=int(cfg["seed"]),
        solver="liblinear",
    )
    base.fit(X_train, y_train)
    calibrated = fit_platt(base, X_val, y_val, int(cfg["seed"]))

    p_val = calibrated.predict_proba(X_val)[:, 1]
    pred_val = (p_val >= 0.5).astype(int)
    metrics = {"val": _metrics(y_val, p_val, pred_val)}

    pre_path = Path(cfg["paths"]["preprocessors"]) / "text_tfidf.joblib"
    model_path = Path(cfg["paths"]["models"]) / "text_scorer.joblib"
    extractor.save(str(pre_path))
    joblib.dump({"model": calibrated, "threshold": 0.5, "modality": "text"}, model_path)

    # Train probs for fusion score matrix (calibrated; mild optimism — fusion fit uses val)
    X_all_train = extractor.transform([texts[i] for i in train_ids])
    p_train = calibrated.predict_proba(X_all_train)[:, 1]

    score_path = Path(cfg["paths"]["models"]) / "text_scores.npz"
    np.savez_compressed(
        score_path,
        train_ids=np.array(train_ids),
        train_p=p_train,
        train_y=y_train,
        val_ids=np.array(val_ids),
        val_p=p_val,
        val_y=y_val,
    )
    print(f"[text] val metrics: {metrics['val']}")
    return metrics


def _train_tabular(
    cfg: dict,
    modality: str,
    X: np.ndarray,
    ids: np.ndarray,
    y: np.ndarray,
    splits: dict,
    use_mlp: bool = True,
) -> dict:
    m_train = _split_mask(ids, "train", splits)
    m_val = _split_mask(ids, "val", splits)
    X_train, y_train = X[m_train], y[m_train]
    X_val, y_val = X[m_val], y[m_val]

    if use_mlp:
        clf = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            max_iter=800,
            random_state=int(cfg["seed"]),
            early_stopping=True,
            validation_fraction=0.15,
        )
    else:
        clf = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=int(cfg["seed"]),
            solver="liblinear",
        )

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )
    sw = compute_sample_weight("balanced", y_train) if use_mlp else None
    if sw is not None:
        pipe.fit(X_train, y_train, clf__sample_weight=sw)
    else:
        pipe.fit(X_train, y_train)

    calibrated = fit_platt(pipe, X_val, y_val, int(cfg["seed"]))
    p_val = calibrated.predict_proba(X_val)[:, 1]
    p_train = calibrated.predict_proba(X_train)[:, 1]
    artifact = {"model": calibrated, "pipeline": pipe, "modality": modality}

    pred_val = (p_val >= 0.5).astype(int)
    metrics = {"val": _metrics(y_val, p_val, pred_val)}

    model_path = Path(cfg["paths"]["models"]) / f"{modality}_scorer.joblib"
    pre_path = Path(cfg["paths"]["preprocessors"]) / f"{modality}_scaler.joblib"
    joblib.dump(artifact, model_path)
    joblib.dump(pipe.named_steps["scaler"], pre_path)

    score_path = Path(cfg["paths"]["models"]) / f"{modality}_scores.npz"
    np.savez_compressed(
        score_path,
        train_ids=ids[m_train],
        train_p=p_train,
        train_y=y_train,
        val_ids=ids[m_val],
        val_p=p_val,
        val_y=y_val,
    )
    print(f"[{modality}] val metrics: {metrics['val']}")
    return metrics


def train_speech(cfg: dict, splits: dict) -> dict:
    cache = Path(cfg["paths"]["feature_cache"])
    speech = np.load(cache / "speech.npz", allow_pickle=True)
    meta = np.load(cache / "meta.npz", allow_pickle=True)
    return _train_tabular(
        cfg,
        "speech",
        speech["X"],
        meta["sample_id"],
        meta["label"].astype(int),
        splits,
        use_mlp=True,
    )


def train_vision(cfg: dict, splits: dict) -> dict:
    cache = Path(cfg["paths"]["feature_cache"])
    vision = np.load(cache / "vision.npz", allow_pickle=True)
    meta = np.load(cache / "meta.npz", allow_pickle=True)
    return _train_tabular(
        cfg,
        "vision",
        vision["X"],
        meta["sample_id"],
        meta["label"].astype(int),
        splits,
        use_mlp=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--modalities",
        default="text,speech,vision",
        help="Comma-separated subset to train",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    samples = read_jsonl(cfg["paths"]["canonical_jsonl"])
    with open(cfg["paths"]["splits"], encoding="utf-8") as f:
        splits = json.load(f)

    wanted = {m.strip() for m in args.modalities.split(",") if m.strip()}
    all_metrics = {}
    if "text" in wanted:
        all_metrics["text"] = train_text(cfg, samples, splits)
    if "speech" in wanted:
        all_metrics["speech"] = train_speech(cfg, splits)
    if "vision" in wanted:
        all_metrics["vision"] = train_vision(cfg, splits)

    out = Path(cfg["paths"]["metrics"]) / "modality_val_metrics.json"
    write_json(out, all_metrics)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
