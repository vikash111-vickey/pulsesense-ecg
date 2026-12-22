"""Probability calibration (temperature scaling) and uncertainty thresholding."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from ml.constants import AAMI_CLASSES


def probs_to_logits(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Convert probability matrix (N, C) to numerically stable log-probabilities."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    return np.log(p)


def fit_temperature(val_probs: np.ndarray, y_val: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation probabilities minimizing NLL."""
    logits = probs_to_logits(val_probs)
    y = np.asarray(y_val, dtype=np.int64)
    idx = np.arange(y.shape[0])

    def _nll(temp: float) -> float:
        scaled = softmax(logits / temp, axis=1)
        p_true = np.clip(scaled[idx, y], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply fitted temperature scaling to predicted probabilities."""
    logits = probs_to_logits(probs)
    return softmax(logits / max(1e-3, float(temperature)), axis=1).astype(np.float32)


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) over confidence bins."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == y).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y.shape[0])
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo == 0.0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def multiclass_brier_score(probs: np.ndarray, y_true: np.ndarray, n_classes: int = 5) -> float:
    """Compute multi-class Brier score (mean squared error vs one-hot targets)."""
    p = np.asarray(probs, dtype=np.float64)
    y_oh = np.eye(n_classes, dtype=np.float64)[np.asarray(y_true, dtype=np.int64)]
    return float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))


def tune_uncertainty_threshold(
    val_probs: np.ndarray,
    y_val: np.ndarray,
    target_confident_accuracy: float = 0.90,
    min_threshold: float = 0.50,
    max_threshold: float = 0.85,
) -> float:
    """Select confidence threshold on validation set without touching test data."""
    conf = np.max(val_probs, axis=1)
    correct = np.argmax(val_probs, axis=1) == y_val

    best_thr = 0.60
    for thr in np.linspace(min_threshold, max_threshold, 8):
        mask = conf >= thr
        if int(np.sum(mask)) < max(20, int(0.4 * len(y_val))):
            continue
        acc = float(np.mean(correct[mask]))
        best_thr = float(thr)
        if acc >= target_confident_accuracy:
            break
    return round(best_thr, 2)


def predict_with_uncertainty(
    probs: np.ndarray,
    threshold: float = 0.60,
) -> list[dict]:
    """Return class label or 'Uncertain' when max calibrated probability < threshold."""
    results: list[dict] = []
    for row in probs:
        idx = int(np.argmax(row))
        conf = float(row[idx])
        is_uncertain = conf < threshold
        results.append(
            {
                "predicted_class": "Uncertain" if is_uncertain else AAMI_CLASSES[idx],
                "top_class": AAMI_CLASSES[idx],
                "confidence": conf,
                "is_uncertain": is_uncertain,
                "probabilities": {cls: float(row[i]) for i, cls in enumerate(AAMI_CLASSES)},
            }
        )
    return results
