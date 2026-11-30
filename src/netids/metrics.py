"""Detection metrics. Scores are 'higher = more suspicious'; an alert is ``score > threshold``."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def threshold_for_fpr(benign_scores: np.ndarray, fpr: float) -> float:
    """Lowest observed threshold that alerts on at most a fraction ``fpr`` of benign rows."""
    s = np.sort(benign_scores)
    allowed = int(np.floor(fpr * len(s) + 1e-9))
    return float(s[max(len(s) - allowed - 1, 0)])


def fpr_at_tpr(y: np.ndarray, scores: np.ndarray, tpr: float) -> float:
    """False-positive rate at the first ROC point that detects at least ``tpr`` of attacks."""
    fp, tp, _ = roc_curve(y, scores, drop_intermediate=False)
    return float(fp[np.searchsorted(tp, tpr, side="left")])


def evaluate(y, scores, categories, val_y, val_scores, target_fpr: float = 0.01) -> dict:
    """Ranking metrics on test, plus behaviour at a threshold fixed on validation benign rows."""
    y = np.asarray(y)
    thr = threshold_for_fpr(val_scores[val_y == 0], target_fpr)
    alert = scores > thr
    cats = np.asarray(categories).astype(str)
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "prevalence": float(y.mean()),
        "fpr_at_90_dr": fpr_at_tpr(y, scores, 0.90),
        "fpr_at_95_dr": fpr_at_tpr(y, scores, 0.95),
        "fpr_at_99_dr": fpr_at_tpr(y, scores, 0.99),
        "threshold": thr,
        "test_fpr": float(alert[y == 0].mean()),
        "detection_rate": float(alert[y == 1].mean()),
        "precision": float(y[alert].mean()) if alert.any() else 0.0,
        "per_class_recall": {c: float(alert[cats == c].mean())
                             for c in sorted(set(cats)) if c != "Normal"},
        "per_class_count": {c: int((cats == c).sum()) for c in sorted(set(cats))},
    }
