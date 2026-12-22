"""Vectorized feature extraction for classical ML baselines (wavelet, shape, stats, R-R)."""

from __future__ import annotations

import numpy as np
import pywt
from scipy.stats import kurtosis, skew


def extract_tabular_features(
    beats: np.ndarray,
    rr_features: np.ndarray | None = None,
) -> np.ndarray:
    """Extract wavelet, morphological shape, statistical, and optional R-R features.

    R-R interval features are included ONLY when `rr_features` is provided
    (i.e. from continuous recordings), matching the scientific rule that R-R
    features apply only where raw recordings provide them.
    """
    arr = np.asarray(beats, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D beats array, got shape {arr.shape}.")
    n, length = arr.shape
    if n == 0:
        cols = 58 if rr_features is None else 67
        return np.empty((0, cols), dtype=np.float32)

    total_energy = np.sum(arr ** 2, axis=1) + 1e-12  # (N,)

    # 1. Vectorized Wavelet DWT (db4, level 4 -> 5 sub-bands x 6 stats = 30 features)
    coeffs = pywt.wavedec(arr, "db4", level=4, axis=1)
    wavelet_cols: list[np.ndarray] = []
    for c in coeffs:
        e = np.sum(c ** 2, axis=1)
        wavelet_cols.extend(
            [
                e,
                np.log1p(e),
                e / total_energy,
                np.mean(c, axis=1),
                np.std(c, axis=1),
                np.max(np.abs(c), axis=1),
            ]
        )

    # 2. Vectorized Shape / Morphological features (15 features)
    has_nz = np.any(arr > 1e-6, axis=1)
    nz_rev = np.argmax((arr > 1e-6)[:, ::-1], axis=1)
    nz_len = np.where(has_nz, length - nz_rev, 0).astype(np.float64)

    qrs_energy = np.sum(arr[:, :15] ** 2, axis=1)
    st_t_energy = np.sum(arr[:, 15:65] ** 2, axis=1)
    tail_energy = np.sum(arr[:, 65:] ** 2, axis=1)
    dx = np.diff(arr, axis=1)
    t_peak_val = np.max(arr[:, 15:65], axis=1)
    t_peak_idx = (15 + np.argmax(arr[:, 15:65], axis=1)).astype(np.float64)
    next_peak_val = np.max(arr[:, 65:150], axis=1)
    med = np.median(arr, axis=1, keepdims=True)
    zc = np.sum(np.diff(np.signbit(arr - med), axis=1), axis=1).astype(np.float64)
    auc = np.trapezoid(arr, axis=1)

    shape_cols = [
        nz_len,
        arr[:, 0],
        np.max(arr[:, :10], axis=1),
        np.min(arr[:, :15], axis=1),
        t_peak_val,
        t_peak_idx,
        next_peak_val,
        qrs_energy / total_energy,
        st_t_energy / total_energy,
        tail_energy / total_energy,
        np.max(dx, axis=1),
        np.min(dx, axis=1),
        np.std(dx, axis=1),
        zc,
        auc,
    ]

    # 3. Vectorized Statistical features (13 features)
    mean_v = np.mean(arr, axis=1)
    std_v = np.std(arr, axis=1)
    var_v = np.var(arr, axis=1)
    skew_v = np.where(std_v > 1e-8, skew(arr, axis=1), 0.0)
    kurt_v = np.where(std_v > 1e-8, kurtosis(arr, axis=1), 0.0)
    p5, p25, p50, p75, p95 = np.percentile(arr, [5, 25, 50, 75, 95], axis=1)
    rms_v = np.sqrt(np.mean(arr ** 2, axis=1))

    stat_cols = [
        mean_v,
        std_v,
        var_v,
        skew_v,
        kurt_v,
        np.min(arr, axis=1),
        np.max(arr, axis=1),
        p50,
        p75 - p25,
        p5,
        p95,
        rms_v,
        total_energy,
    ]

    base = np.column_stack(wavelet_cols + shape_cols + stat_cols).astype(np.float32)
    base = np.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0)

    if rr_features is None:
        return base

    rr = np.asarray(rr_features, dtype=np.float32)
    if rr.shape != (n, 4):
        raise ValueError(f"Expected rr_features shape {(n, 4)}, got {rr.shape}.")

    pre = rr[:, 0:1]
    post = rr[:, 1:2]
    local = np.maximum(rr[:, 2:3], 1e-4)
    glob = np.maximum(rr[:, 3:4], 1e-4)
    rr_ratios = np.hstack(
        [
            rr,
            pre / local,
            post / local,
            pre / np.maximum(post, 1e-4),
            post - pre,
            pre / glob,
        ]
    ).astype(np.float32)
    return np.hstack([base, np.nan_to_num(rr_ratios, nan=0.0, posinf=0.0, neginf=0.0)])
