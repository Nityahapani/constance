"""Reference LucasBench v2 submission: Ridge regression with standardized features."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


class Estimator:
    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self._mu = np.zeros(1)
        self._sd = np.ones(1)
        self._model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray, env: np.ndarray) -> Estimator:
        _ = env
        self._mu = np.mean(X, axis=0)
        sd = np.std(X, axis=0)
        self._sd = np.where(sd > 1e-8, sd, 1.0)
        self._model.fit((X - self._mu) / self._sd, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict((X - self._mu) / self._sd), dtype=float)
