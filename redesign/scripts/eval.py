#!/usr/bin/env python3
"""Evaluate frozen scorers + fusion on the held-out test split once → metrics/test_metrics.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.common import ensure_dirs, load_config, read_jsonl, write_json  # noqa: E402
from features.text import TextFeatureExtractor  # noqa: E402


def _basic(y_true, y_prob, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": cm,
        "n": int(len(y_true)),
        "base_rate_deceptive": float(np.mean(y_true)),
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


def _predict_text(cfg, samples_by_id, test_ids) -> np.ndarray:
    extractor = TextFeatureExtractor.load(str(Path(cfg["paths"]["preprocessors"]) / "text_tfidf.joblib"))
    art = joblib.load(Path(cfg["paths"]["models"]) / "text_scorer.joblib")
    model = art["model"]
    texts = [samples_by_id[i]["transcript"] for i in test_ids]
    X = extractor.transform(texts)
    return model.predict_proba(X)[:, 1]


def _predict_tabular(cfg, modality: str, test_ids: list[str]) -> np.ndarray:
    cache = Path(cfg["paths"]["feature_cache"])
    pack = np.load(cache / f"{modality}.npz", allow_pickle=True)
    meta = np.load(cache / "meta.npz", allow_pickle=True)
    id_to_row = {sid: i for i, sid in enumerate(meta["sample_id"].tolist())}
    X = pack["X"]
    rows = [id_to_row[sid] for sid in test_ids]
    Xm = X[rows]
    art = joblib.load(Path(cfg["paths"]["models"]) / f"{modality}_scorer.joblib")
    model = art.get("model") or art["pipeline"]
    return model.predict_proba(Xm)[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)

    samples = read_jsonl(cfg["paths"]["canonical_jsonl"])
    samples_by_id = {s["sample_id"]: s for s in samples}
    with open(cfg["paths"]["splits"], encoding="utf-8") as f:
        splits = json.load(f)
    test_ids = splits["test"]
    y = np.array([samples_by_id[i]["label"] for i in test_ids], dtype=int)

    p_text = _predict_text(cfg, samples_by_id, test_ids)
    p_speech = _predict_tabular(cfg, "speech", test_ids)
    p_vision = _predict_tabular(cfg, "vision", test_ids)

    fusion_art = joblib.load(Path(cfg["paths"]["models"]) / "fusion.joblib")
    fusion = fusion_art["fusion"]
    tau_truth = float(fusion_art["tau_truth"])
    tau_lie = float(fusion_art["tau_lie"])
    forced_t = float(fusion_art.get("forced_threshold", 0.5))
    X = np.column_stack([p_text, p_speech, p_vision])
    p_fuse = fusion.predict_proba(X)[:, 1]
    forced = (p_fuse >= forced_t).astype(int)
    decisions = np.full(len(p_fuse), -1, dtype=int)
    decisions[p_fuse <= tau_truth] = 0
    decisions[p_fuse >= tau_lie] = 1
    decided = decisions != -1

    report = {
        "dataset": "real-life-trial",
        "n_test": int(len(test_ids)),
        "label_coding": {"truthful": 0, "deceptive": 1},
        "modalities": {
            "text": _basic(y, p_text, (p_text >= 0.5).astype(int)),
            "speech": _basic(y, p_speech, (p_speech >= 0.5).astype(int)),
            "vision": _basic(y, p_vision, (p_vision >= 0.5).astype(int)),
        },
        "fusion": {
            "method": "logistic_stacking",
            "forced_choice": {**_basic(y, p_fuse, forced), "threshold": forced_t},
            "selective_prediction": {
                "tau_truth": tau_truth,
                "tau_lie": tau_lie,
                "coverage": float(decided.mean()),
                "n_decided": int(decided.sum()),
                "n_uncertain": int((~decided).sum()),
                "metrics_on_decided": _basic(y[decided], p_fuse[decided], decisions[decided])
                if decided.any()
                else None,
            },
            "coef": {
                "intercept": float(fusion.intercept_[0]),
                "weights": {
                    m: float(w)
                    for m, w in zip(fusion_art["modalities"], fusion.coef_[0])
                },
            },
        },
        "per_sample": [
            {
                "sample_id": sid,
                "label": int(yi),
                "p_text": float(pt),
                "p_speech": float(ps),
                "p_vision": float(pv),
                "p_fuse": float(pf),
                "decision": {0: "Truth", 1: "Lie", -1: "Uncertain"}[int(d)],
            }
            for sid, yi, pt, ps, pv, pf, d in zip(
                test_ids, y, p_text, p_speech, p_vision, p_fuse, decisions
            )
        ],
        "honesty_notes": [
            "Metrics regenerated by eval.py on frozen stratified test split.",
            "N=121 Real-life Trial; no speaker IDs → stratified splits may leak speakers across splits.",
            "Student-scale models (TF-IDF+LR text; MLP/LR speech & vision; logistic stacking fusion).",
            "Do not compare these numbers to legacy unverifiable 85%/82%/84% claims.",
            "Not suitable for employment, interrogation, or high-stakes decisions.",
        ],
    }

    out = Path(cfg["paths"]["metrics"]) / "test_metrics.json"
    write_json(out, report)
    # Compact summary without per_sample for Results/
    summary = {k: v for k, v in report.items() if k != "per_sample"}
    write_json(Path(cfg["paths"]["results"]) / "test_metrics_summary.json", summary)
    print(json.dumps(summary["fusion"], indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
