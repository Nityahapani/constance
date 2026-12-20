"""Reference Anchor Regression submission for LucasBench v2 (`constance score-submission`)."""

from __future__ import annotations

import numpy as np

from constance.invariance import select_anchor_gamma


class Estimator:
    """Cross-validated Anchor Regression (Rothenhaeusler et al. 2021)."""

    def __init__(self) -> None:
        self._intercept = 0.0
        self._coef = np.zeros(0, dtype=float)

    def fit(self, X: np.ndarray, y: np.ndarray, env: np.ndarray) -> Estimator:
        res = select_anchor_gamma(np.asarray(X, dtype=float), np.asarray(y, dtype=float), np.asarray(env))["fit"]
        self._intercept = float(res.intercept)
        self._coef = np.asarray(res.coef, dtype=float)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._intercept + np.asarray(X, dtype=float) @ self._coef
