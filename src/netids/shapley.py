"""Monte-Carlo Shapley values by permutation sampling (Strumbelj & Kononenko, 2014)."""

from __future__ import annotations

from typing import Callable

import numpy as np


def shapley_values(predict: Callable[[np.ndarray], np.ndarray], x: np.ndarray,
                   background: np.ndarray, n_permutations: int = 100,
                   seed: int = 0) -> np.ndarray:
    """Interventional Shapley values of ``predict`` for each row of ``x``.

    Each permutation starts from a random background row and switches features to the
    explained row's values one at a time; a feature's value is the average change in output
    when it is switched. For every permutation the changes sum to
    ``predict(x) - predict(background row)``.
    """
    rng = np.random.default_rng(seed)
    n, d = x.shape
    phi = np.zeros((n, d))
    for i in range(n):
        orders = np.array([rng.permutation(d) for _ in range(n_permutations)])
        base = background[rng.integers(len(background), size=n_permutations)]
        rank = np.argsort(orders, axis=1)  # position of each feature in each order
        switched = rank[:, None, :] < np.arange(d + 1)[None, :, None]  # (perm, step, feature)
        steps = np.where(switched, x[i], base[:, None, :])
        out = predict(steps.reshape(-1, d)).reshape(n_permutations, d + 1)
        np.add.at(phi[i], orders.ravel(), np.diff(out, axis=1).ravel())
    return phi / n_permutations
