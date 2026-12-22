"""Class imbalance handling strictly on the training split (weights & augmentation)."""

from __future__ import annotations

import numpy as np


def compute_class_weights_dict(y_train: np.ndarray, max_weight: float = 25.0) -> dict[int, float]:
    """Compute inverse-frequency balanced class weights capped for training stability."""
    y = np.asarray(y_train, dtype=np.int64)
    classes, counts = np.unique(y, return_counts=True)
    total = float(y.size)
    n_classes = float(len(classes))
    weights: dict[int, float] = {}
    for cls, cnt in zip(classes, counts):
        w = total / (n_classes * float(cnt))
        weights[int(cls)] = float(min(w, max_weight))
    return weights


def augment_ecg_beats(
    beats: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.025,
    scale_range: tuple[float, float] = (0.85, 1.15),
    max_shift: int = 3,
) -> np.ndarray:
    """Apply realistic ECG waveform augmentations (noise, amplitude scaling, small shifts)."""
    out = beats.astype(np.float32, copy=True)
    n, length = out.shape

    # Small temporal shifts (preserve trailing zero-pad structure roughly via roll + zero fill)
    shifts = rng.integers(-max_shift, max_shift + 1, size=n)
    for i, s in enumerate(shifts):
        if s > 0:
            out[i, s:] = out[i, :-s]
            out[i, :s] = out[i, s]
        elif s < 0:
            out[i, :s] = out[i, -s:]
            out[i, s:] = 0.0

    # Amplitude scaling
    scales = rng.uniform(scale_range[0], scale_range[1], size=(n, 1)).astype(np.float32)
    out *= scales

    # Additive Gaussian noise on active (non-zero-padded) samples
    active_mask = out > 0.0
    noise = rng.normal(0.0, noise_std, size=(n, length)).astype(np.float32)
    out = np.where(active_mask, out + noise, 0.0)
    return np.clip(out, 0.0, 1.0)


def oversample_and_augment_training_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    target_per_class: int = 8000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Oversample minority classes and downsample majority ONLY on training split."""
    rng = np.random.default_rng(seed)
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    for cls in np.unique(y_train):
        idx = np.flatnonzero(y_train == cls)
        n_cls = idx.size
        effective_target = min(target_per_class, max(200, n_cls * 30)) if n_cls < 50 else target_per_class
        if n_cls >= effective_target:
            chosen = rng.choice(idx, size=effective_target, replace=False)
            x_parts.append(X_train[chosen])
            y_parts.append(np.full(effective_target, cls, dtype=np.int64))
        else:
            # Keep all original minority samples + augmented resampled copies
            n_extra = effective_target - n_cls
            extra_idx = rng.choice(idx, size=n_extra, replace=True)
            aug = augment_ecg_beats(X_train[extra_idx], rng=rng)
            x_parts.append(np.vstack([X_train[idx], aug]))
            y_parts.append(np.full(effective_target, cls, dtype=np.int64))

    X_bal = np.vstack(x_parts)
    y_bal = np.concatenate(y_parts)
    perm = rng.permutation(X_bal.shape[0])
    return X_bal[perm], y_bal[perm]
