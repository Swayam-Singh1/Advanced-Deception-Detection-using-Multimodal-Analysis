#!/usr/bin/env python3
"""Logistic stacking fusion on modality probabilities + Uncertain band tuning on val."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features.common import ensure_dirs, load_config, write_json  # noqa: E402


def _load_scores(models_dir: Path, modality: str) -> dict:
    path = models_dir / f"{modality}_scores.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run train_modality.py first")
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def _align(modalities: list[str], split: str, models_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    packs = {m: _load_scores(models_dir, m) for m in modalities}
    # Intersection of IDs present in all modality score files for this split
    id_sets = [set(packs[m][f"{split}_ids"].tolist()) for m in modalities]
    common = sorted(set.intersection(*id_sets))
    if not common:
        raise RuntimeError(f"No common {split} IDs across modalities")

    def gather(m: str):
        ids = packs[m][f"{split}_ids"].tolist()
        p = packs[m][f"{split}_p"]
        y = packs[m][f"{split}_y"]
        idx = {sid: i for i, sid in enumerate(ids)}
        order = [idx[sid] for sid in common]
        return p[order], y[order]

    cols = []
    y_ref = None
    for m in modalities:
        p, y = gather(m)
        cols.append(p.reshape(-1, 1))
        if y_ref is None:
            y_ref = y
        else:
            if not np.array_equal(y_ref, y):
                raise RuntimeError(f"Label mismatch while aligning {m} on {split}")
    X = np.hstack(cols).astype(np.float64)
    return X, y_ref.astype(int), np.array(common)


def tune_thresholds(y: np.ndarray, p: np.ndarray) -> tuple[float, float, dict]:
    """Pick (tau_truth, tau_lie) on val.

    Prefer coverage in [0.4, 0.9] maximizing F1 on decided samples.
    If the probability mass is narrow (small N), fall back to empirical quantiles.
    """
    best = None
    records = []
    lo_grid = np.unique(np.concatenate([np.linspace(0.15, 0.49, 18), np.quantile(p, [0.2, 0.3, 0.4])]))
    hi_grid = np.unique(np.concatenate([np.linspace(0.51, 0.85, 18), np.quantile(p, [0.6, 0.7, 0.8])]))
    for t_lo in lo_grid:
        for t_hi in hi_grid:
            if t_hi <= t_lo + 0.02:
                continue
            mask = (p <= t_lo) | (p >= t_hi)
            cov = float(mask.mean())
            if cov < 0.35 or mask.sum() < 3:
                continue
            pred = np.where(p[mask] >= t_hi, 1, 0)
            f1 = float(f1_score(y[mask], pred, zero_division=0))
            acc = float(accuracy_score(y[mask], pred))
            rec = {
                "tau_truth": float(t_lo),
                "tau_lie": float(t_hi),
                "coverage": cov,
                "f1": f1,
                "accuracy": acc,
            }
            records.append(rec)
            # Prefer higher F1, then coverage closer to 0.7
            key = (f1, -abs(cov - 0.7))
            if best is None or key > best[0]:
                best = (key, rec)
    if best is None:
        t_lo = float(np.quantile(p, 0.35))
        t_hi = float(np.quantile(p, 0.65))
        if t_hi <= t_lo:
            t_lo, t_hi = 0.45, 0.55
        mask = (p <= t_lo) | (p >= t_hi)
        rec = {
            "tau_truth": t_lo,
            "tau_lie": t_hi,
            "coverage": float(mask.mean()),
            "f1": None,
            "accuracy": None,
            "fallback": "quantile_band",
        }
        return t_lo, t_hi, {"selected": rec, "grid": records}
    return (
        best[1]["tau_truth"],
        best[1]["tau_lie"],
        {
            "selected": best[1],
            "grid_top": sorted(records, key=lambda r: (-r["f1"], -r["coverage"]))[:10],
            "p_val_stats": {
                "min": float(p.min()),
                "max": float(p.max()),
                "mean": float(p.mean()),
                "std": float(p.std()),
            },
        },
    )


def decide(p: np.ndarray, tau_truth: float, tau_lie: float) -> np.ndarray:
    """Return 0=truth, 1=lie, -1=uncertain."""
    out = np.full(p.shape, -1, dtype=int)
    out[p <= tau_truth] = 0
    out[p >= tau_lie] = 1
    return out


def tune_forced_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Val-tuned binary threshold maximizing F1 (fallback 0.5)."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.unique(np.concatenate([np.linspace(0.2, 0.8, 31), p])):
        pred = (p >= t).astype(int)
        f1 = float(f1_score(y, pred, zero_division=0))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    models_dir = Path(cfg["paths"]["models"])
    modalities = ["text", "speech", "vision"]

    X_val, y_val, val_ids = _align(modalities, "val", models_dir)
    X_train, y_train, train_ids = _align(modalities, "train", models_dir)

    # Fit stacking on train modality scores; tune Uncertain band on val (test untouched).
    # Note: train modality scores are not strict OOF — with N=121 this is the practical
    # student-scale choice; document optimism risk vs fitting fusion on 18 val rows only.
    fusion = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=int(cfg["seed"]),
        solver="liblinear",
    )
    fusion.fit(X_train, y_train)

    p_val = fusion.predict_proba(X_val)[:, 1]
    tau_truth, tau_lie, tune_info = tune_thresholds(y_val, p_val)
    # Keep an abstention band straddling the forced threshold when possible
    forced_t = tune_forced_threshold(y_val, p_val)
    if not (tau_truth < forced_t < tau_lie):
        span = max(0.08, float(np.std(p_val)))
        tau_truth = float(max(0.05, forced_t - span))
        tau_lie = float(min(0.95, forced_t + span))
        tune_info["adjusted_to_forced"] = {
            "forced_threshold": forced_t,
            "tau_truth": tau_truth,
            "tau_lie": tau_lie,
        }
    decisions = decide(p_val, tau_truth, tau_lie)
    forced_pred = (p_val >= forced_t).astype(int)

    val_report = {
        "forced_choice": {
            "threshold": forced_t,
            "accuracy": float(accuracy_score(y_val, forced_pred)),
            "f1": float(f1_score(y_val, forced_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_val, p_val)) if len(np.unique(y_val)) > 1 else None,
        },
        "selective": {
            "tau_truth": tau_truth,
            "tau_lie": tau_lie,
            "coverage": float((decisions != -1).mean()),
            "accuracy_on_decided": float(
                accuracy_score(y_val[decisions != -1], decisions[decisions != -1])
            )
            if (decisions != -1).any()
            else None,
            "f1_on_decided": float(
                f1_score(y_val[decisions != -1], decisions[decisions != -1], zero_division=0)
            )
            if (decisions != -1).any()
            else None,
        },
        "fusion_coef": {
            "intercept": float(fusion.intercept_[0]),
            "weights": {m: float(w) for m, w in zip(modalities, fusion.coef_[0])},
        },
        "tune": tune_info,
        "n_val": int(len(y_val)),
        "n_train_scores_available": int(len(y_train)),
        "fit_split": "train",
        "threshold_split": "val",
    }

    artifact = {
        "fusion": fusion,
        "modalities": modalities,
        "tau_truth": tau_truth,
        "tau_lie": tau_lie,
        "forced_threshold": forced_t,
        "method": "logistic_stacking",
        "fit_split": "train",
        "threshold_split": "val",
    }
    out_model = models_dir / "fusion.joblib"
    joblib.dump(artifact, out_model)
    # Also store calibrators meta (modality calib is inside scorers; fusion uses LR probs)
    joblib.dump(
        {"tau_truth": tau_truth, "tau_lie": tau_lie, "modalities": modalities},
        models_dir / "calibrators.joblib",
    )
    write_json(Path(cfg["paths"]["metrics"]) / "fusion_val_metrics.json", val_report)
    # Persist val score matrix for eval reuse
    np.savez_compressed(
        models_dir / "fusion_val_scores.npz",
        ids=val_ids,
        X=X_val,
        y=y_val,
        p_fuse=p_val,
    )
    print(json.dumps(val_report["forced_choice"], indent=2))
    print(json.dumps(val_report["selective"], indent=2))
    print(f"Wrote {out_model}")


if __name__ == "__main__":
    main()
