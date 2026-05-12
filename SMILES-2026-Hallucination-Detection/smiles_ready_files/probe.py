"""Probe classifier for SMILES hallucination detection.

A small sklearn-based probe is used instead of a deep network because the
labelled dataset is small. The class keeps the public interface required by
solution.py/evaluate.py: fit, fit_hyperparameters, predict, predict_proba.
"""
from __future__ import annotations

import numpy as np
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class HallucinationProbe(nn.Module):
    """Binary classifier for truthful vs hallucinated responses."""

    def __init__(self) -> None:
        super().__init__()
        self._threshold: float = 0.5
        self._clf: Pipeline | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HallucinationProbe":
        """Fit the probe on feature vectors."""
        n_samples, n_features = X.shape
        # PCA reduces noise and overfitting. The dimension is chosen safely for
        # small folds and never exceeds the available rank.
        n_components = int(min(128, n_features, max(2, n_samples - 1)))

        self._clf = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components, random_state=42)),
                (
                    "logreg",
                    LogisticRegression(
                        C=0.7,
                        penalty="l2",
                        solver="lbfgs",
                        class_weight="balanced",
                        max_iter=3000,
                        random_state=42,
                    ),
                ),
            ]
        )
        self._clf.fit(X, y.astype(int))
        return self

    def fit_hyperparameters(self, X_val: np.ndarray, y_val: np.ndarray) -> "HallucinationProbe":
        """Tune the classification threshold on validation data by F1."""
        probs = self.predict_proba(X_val)[:, 1]
        candidates = np.unique(np.concatenate([probs, np.linspace(0.05, 0.95, 181)]))

        best_threshold = 0.5
        best_f1 = -1.0
        for threshold in candidates:
            pred = (probs >= threshold).astype(int)
            score = f1_score(y_val.astype(int), pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_threshold = float(threshold)

        self._threshold = best_threshold
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels: 0 = truthful, 1 = hallucinated."""
        return (self.predict_proba(X)[:, 1] >= self._threshold).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities with column 1 = hallucination probability."""
        if self._clf is None:
            raise RuntimeError("Call fit() before predict_proba().")
        return self._clf.predict_proba(X)
