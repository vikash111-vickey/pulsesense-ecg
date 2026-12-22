"""Evaluation metrics suite: accuracy, macro F1, per-class P/R, CM, ROC-AUC, size, latency."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from ml.calibration import expected_calibration_error, multiclass_brier_score
from ml.constants import AAMI_CLASSES


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    inference_total_ms: float | None = None,
    artifact_path: Path | None = None,
    uncertainty_threshold: float = 0.60,
) -> dict:
    """Compute comprehensive metrics required by Phase 2 evaluation."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    y_pred = np.argmax(p, axis=1)
    labels = list(range(len(AAMI_CLASSES)))

    acc = float(accuracy_score(y, y_pred))
    macro_f1 = float(f1_score(y, y_pred, labels=labels, average="macro", zero_division=0))
    # Also compute macro F1 over classes with >= 20 test samples (e.g. N, S, V, F on strict DS2)
    counts = np.bincount(y, minlength=len(AAMI_CLASSES))
    major_labels = [i for i in labels if counts[i] >= 20]
    macro_f1_present = float(
        f1_score(y, y_pred, labels=major_labels, average="macro", zero_division=0)
    ) if major_labels else macro_f1

    prec, rec, f1, sup = precision_recall_fscore_support(
        y, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        cls: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, cls in enumerate(AAMI_CLASSES)
    }

    cm = confusion_matrix(y, y_pred, labels=labels).tolist()

    # Per-class one-vs-rest ROC-AUC where both classes exist in y_true
    per_class_auc: dict[str, float | None] = {}
    valid_aucs: list[float] = []
    for i, cls in enumerate(AAMI_CLASSES):
        y_bin = (y == i).astype(np.int64)
        if np.any(y_bin == 1) and np.any(y_bin == 0):
            auc_val = float(roc_auc_score(y_bin, p[:, i]))
            per_class_auc[cls] = round(auc_val, 4)
            valid_aucs.append(auc_val)
        else:
            per_class_auc[cls] = None

    macro_roc_auc = round(float(np.mean(valid_aucs)), 4) if valid_aucs else None

    # Uncertainty coverage / accuracy at threshold
    max_conf = np.max(p, axis=1)
    confident_mask = max_conf >= uncertainty_threshold
    coverage = float(np.mean(confident_mask))
    confident_acc = (
        float(np.mean((y_pred[confident_mask] == y[confident_mask])))
        if np.any(confident_mask)
        else None
    )

    model_size_mb = (
        round(artifact_path.stat().st_size / (1024.0 * 1024.0), 4)
        if artifact_path is not None and artifact_path.exists()
        else None
    )
    ms_per_beat = (
        round(float(inference_total_ms) / max(1, len(y)), 5)
        if inference_total_ms is not None
        else None
    )

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_f1_major_classes": round(macro_f1_present, 4),
        "macro_roc_auc": macro_roc_auc,
        "per_class_roc_auc": per_class_auc,
        "per_class": per_class,
        "confusion_matrix": cm,
        "ece": round(expected_calibration_error(p, y), 4),
        "brier_score": round(multiclass_brier_score(p, y, len(AAMI_CLASSES)), 4),
        "uncertainty_threshold": uncertainty_threshold,
        "confident_coverage": round(coverage, 4),
        "confident_accuracy": round(confident_acc, 4) if confident_acc is not None else None,
        "inference_total_ms": round(float(inference_total_ms), 2) if inference_total_ms is not None else None,
        "inference_ms_per_beat": ms_per_beat,
        "model_size_mb": model_size_mb,
    }


def benchmark_inference_time(predict_fn: Callable[[np.ndarray], np.ndarray], X: np.ndarray) -> tuple[np.ndarray, float]:
    """Run one warmup call (tiny slice) then time full prediction in milliseconds."""
    import time

    _ = predict_fn(X[: min(16, len(X))])
    t0 = time.perf_counter()
    probs = predict_fn(X)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return probs, elapsed_ms
