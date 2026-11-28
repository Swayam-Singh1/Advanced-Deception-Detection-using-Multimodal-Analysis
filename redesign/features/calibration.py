"""Platt scaling helper shared by train + serve (pickle-safe module path)."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattCalibratedModel:
    """Base estimator + logistic Platt scaling fit on a held-out calibration set."""

    def __init__(self, base, calibrator: LogisticRegression):
        self.base = base
        self.calibrator = calibrator

    def _raw_proba(self, X) -> np.ndarray:
        if hasattr(self.base, "predict_proba"):
            return self.base.predict_proba(X)[:, 1]
        scores = np.asarray(self.base.decision_function(X), dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-scores))

    def predict_proba(self, X) -> np.ndarray:
        raw = self._raw_proba(X).reshape(-1, 1)
        return self.calibrator.predict_proba(raw)

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def fit_platt(base, X_cal, y_cal, seed: int = 42) -> PlattCalibratedModel:
    if hasattr(base, "predict_proba"):
        raw = base.predict_proba(X_cal)[:, 1].reshape(-1, 1)
    else:
        raw = np.asarray(base.decision_function(X_cal), dtype=np.float64).reshape(-1, 1)
        raw = 1.0 / (1.0 + np.exp(-raw))
    calibrator = LogisticRegression(max_iter=1000, random_state=seed)
    calibrator.fit(raw, y_cal)
    return PlattCalibratedModel(base, calibrator)
