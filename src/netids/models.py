"""Detectors with one interface: ``fit(X, y)`` then ``score(X)`` (higher = more suspicious)."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor

from . import N_THREADS

SUPERVISED = ("logreg", "random_forest", "grad_boost")
ANOMALY = ("iso_forest", "autoencoder")
ENCODING = {"logreg": "linear", "autoencoder": "linear",
            "random_forest": "tree", "grad_boost": "tree", "iso_forest": "tree"}


class Supervised:
    def __init__(self, estimator) -> None:
        self.estimator = estimator

    def fit(self, x, y):
        self.estimator.fit(x, y)
        return self

    def score(self, x):
        return self.estimator.predict_proba(x)[:, 1]


class IsoForest:
    """Isolation Forest fitted on benign rows only (labels are used only to select them)."""

    def __init__(self, seed: int) -> None:
        self.model = IsolationForest(n_estimators=200, max_samples=4096, n_jobs=N_THREADS,
                                     random_state=seed)

    def fit(self, x, y):
        self.model.fit(x[y == 0])
        return self

    def score(self, x):
        return -self.model.score_samples(x)


class Autoencoder:
    """Bottleneck MLP trained to reconstruct benign rows; the score is the squared error."""

    def __init__(self, seed: int, max_rows: int = 100_000, max_iter: int = 30) -> None:
        self.seed, self.max_rows = seed, max_rows
        self.model = MLPRegressor(hidden_layer_sizes=(32, 8, 32), batch_size=512,
                                  max_iter=max_iter, early_stopping=True, n_iter_no_change=5,
                                  random_state=seed)

    def fit(self, x, y):
        benign = x[y == 0]
        if len(benign) > self.max_rows:
            keep = np.random.default_rng(self.seed).choice(len(benign), self.max_rows,
                                                           replace=False)
            benign = benign[keep]
        self.model.set_params(batch_size=min(512, len(benign)))
        self.model.fit(benign, benign)
        return self

    def score(self, x):
        out = np.empty(len(x), dtype=np.float64)
        for i in range(0, len(x), 100_000):
            chunk = x[i : i + 100_000]
            out[i : i + 100_000] = ((self.model.predict(chunk) - chunk) ** 2).mean(axis=1)
        return out


def make_model(name: str, seed: int):
    if name == "logreg":
        return Supervised(LogisticRegression(C=1.0, class_weight="balanced", max_iter=300))
    if name == "random_forest":
        return Supervised(RandomForestClassifier(
            n_estimators=100, min_samples_leaf=2, max_samples=0.5, n_jobs=N_THREADS,
            random_state=seed))
    if name == "grad_boost":
        # Early stopping off: its internal split would be a random split of the training rows.
        return Supervised(HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
            l2_regularization=1.0, early_stopping=False, random_state=seed))
    if name == "iso_forest":
        return IsoForest(seed)
    if name == "autoencoder":
        return Autoencoder(seed)
    raise ValueError(f"unknown model {name!r}")
