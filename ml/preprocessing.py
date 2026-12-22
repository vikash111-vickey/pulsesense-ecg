"""Shared ECG preprocessing module for both training and live/file inference.

Pipeline matching the MIT-BIH 125 Hz 187-sample beat representation
(Kachuee et al., 2018, arXiv:1805.00794):
  1. Validate and sanitize 1D ECG signal (finite values, non-empty, valid fs).
  2. Resample to 125 Hz (exact rational polyphase resampling when possible).
  3. Remove baseline wander (200 ms + 600 ms two-stage median filter) and
     high-frequency / powerline noise (40 Hz 4th-order zero-phase Butterworth LPF).
  4. Detect R-peaks using QRS bandpass (5-15 Hz), derivative-squared energy,
     150 ms moving-window integration, and local adaptive thresholding.
  5. Process in 10-second windows: min-max scale to [0, 1], compute median R-R
     interval T, extract [r_peak : r_peak + round(1.2 * T)], clip to [0, 1],
     and zero-pad to 187 samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.signal import butter, find_peaks, resample, resample_poly, sosfiltfilt

from ml.constants import (
    BEAT_LENGTH,
    DEFAULT_RR_SAMPLES,
    MAX_RR_SAMPLES,
    MIN_RR_SAMPLES,
    RR_WINDOW_MULTIPLIER,
    TARGET_FS,
    WINDOW_SECONDS,
)


@dataclass(frozen=True)
class BeatSegmentationResult:
    """Output of the shared ECG preprocessing pipeline."""

    beats: np.ndarray            # shape (N, 187), float32, values in [0, 1]
    r_peaks: np.ndarray          # shape (N,), int64 sample indices at 125 Hz
    nonzero_lengths: np.ndarray  # shape (N,), int64 unpadded beat lengths
    window_t_samples: np.ndarray # shape (N,), float32 median RR T per beat's window
    rr_features: np.ndarray      # shape (N, 4): [pre_rr_s, post_rr_s, local_rr_s, global_rr_s]
    signal_125hz_clean: np.ndarray  # shape (M,), float64 cleaned 125 Hz signal
    fs: int = TARGET_FS


def _validate_and_sanitize_signal(signal: np.ndarray, fs: float) -> np.ndarray:
    """Ensure signal is a finite 1D float64 array and fs is strictly positive."""
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"Sampling rate fs must be a positive finite number, got {fs}.")

    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"ECG signal must be 1D, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("ECG signal cannot be empty.")

    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        raise ValueError("ECG signal contains no finite values.")
    if not np.all(finite_mask):
        idx = np.arange(arr.size)
        arr = np.interp(idx, idx[finite_mask], arr[finite_mask])
    return arr


def resample_to_125hz(signal: np.ndarray, fs: float) -> np.ndarray:
    """Resample a 1D ECG signal from `fs` Hz to 125 Hz."""
    arr = _validate_and_sanitize_signal(signal, fs)
    if abs(float(fs) - TARGET_FS) < 1e-6:
        return arr.copy()

    frac = Fraction(TARGET_FS / float(fs)).limit_denominator(1000)
    if abs(frac.numerator / frac.denominator - TARGET_FS / float(fs)) < 1e-6:
        return np.asarray(resample_poly(arr, frac.numerator, frac.denominator), dtype=np.float64)

    target_len = max(1, int(round(arr.size * TARGET_FS / float(fs))))
    return np.asarray(resample(arr, target_len), dtype=np.float64)


def remove_baseline_wander_and_noise(
    signal_125hz: np.ndarray,
    fs: float = float(TARGET_FS),
) -> np.ndarray:
    """Remove baseline drift via 200 ms + 600 ms median filters and apply 40 Hz LPF."""
    arr = _validate_and_sanitize_signal(signal_125hz, fs)
    if arr.size < 4:
        return arr - float(np.median(arr))

    k_200ms = max(3, int(round(0.200 * fs)) | 1)
    k_600ms = max(5, int(round(0.600 * fs)) | 1)
    baseline = median_filter(median_filter(arr, size=k_200ms, mode="nearest"), size=k_600ms, mode="nearest")
    detrended = arr - baseline

    cutoff = min(40.0, 0.45 * fs)
    if detrended.size > 18 and cutoff > 1.0:
        sos_lp = butter(4, cutoff, btype="lowpass", fs=fs, output="sos")
        detrended = sosfiltfilt(sos_lp, detrended)
    return np.asarray(detrended, dtype=np.float64)


def detect_r_peaks(
    signal_125hz: np.ndarray,
    fs: float = float(TARGET_FS),
    min_rr_sec: float = 0.20,
) -> np.ndarray:
    """Detect R-peak sample indices on a cleaned 125 Hz ECG signal."""
    arr = _validate_and_sanitize_signal(signal_125hz, fs)
    if arr.size < max(20, int(0.5 * fs)) or float(np.ptp(arr)) < 1e-8:
        return np.empty(0, dtype=np.int64)

    sos_qrs = butter(2, [5.0, min(15.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    qrs = sosfiltfilt(sos_qrs, arr)
    diff_sq = np.diff(qrs, prepend=qrs[0]) ** 2

    mwi_len = max(3, int(round(0.150 * fs)))
    mwi = np.convolve(diff_sq, np.ones(mwi_len, dtype=np.float64) / mwi_len, mode="same")

    # Local 4-second adaptive threshold capped against extreme noise spikes
    env_win = max(mwi_len, int(round(4.0 * fs)))
    local_env = maximum_filter1d(mwi, size=env_win)
    med_env = float(np.median(local_env))
    if med_env <= 1e-12:
        med_env = float(np.percentile(mwi, 95))
    if med_env <= 1e-12:
        return np.empty(0, dtype=np.int64)

    adaptive_thr = np.maximum(0.14 * np.minimum(local_env, 3.0 * med_env), 0.04 * med_env)
    refractory = max(1, int(round(min_rr_sec * fs)))
    cand, _ = find_peaks(mwi, distance=refractory)
    cand = cand[mwi[cand] >= adaptive_thr[cand]]
    if cand.size == 0:
        return np.empty(0, dtype=np.int64)

    search_half = max(2, int(round(0.064 * fs)))  # +/- 64 ms (~8 samples at 125 Hz)
    refined: list[int] = []
    for c in cand:
        lo = max(0, int(c) - search_half)
        hi = min(arr.size, int(c) + search_half + 1)
        idx = lo + int(np.argmax(np.abs(arr[lo:hi])))
        if not refined or idx - refined[-1] >= refractory:
            refined.append(idx)
    return np.asarray(refined, dtype=np.int64)


def _compute_rr_features(r_peaks: np.ndarray, fs: float, fallback_t_samples: float) -> np.ndarray:
    """Compute [pre_rr_s, post_rr_s, local_10_rr_s, global_rr_s] for each beat."""
    n = int(r_peaks.size)
    if n == 0:
        return np.empty((0, 4), dtype=np.float32)

    fallback_sec = float(fallback_t_samples / fs)
    if n == 1:
        return np.full((1, 4), fallback_sec, dtype=np.float32)

    diffs_sec = np.diff(r_peaks).astype(np.float64) / fs
    global_rr = float(np.median(diffs_sec))

    feats = np.empty((n, 4), dtype=np.float32)
    for i in range(n):
        pre_rr = float(diffs_sec[i - 1]) if i > 0 else float(diffs_sec[0])
        post_rr = float(diffs_sec[i]) if i < n - 1 else float(diffs_sec[-1])
        lo = max(0, i - 5)
        hi = min(diffs_sec.size, i + 5)
        local_rr = float(np.mean(diffs_sec[lo:hi])) if hi > lo else global_rr
        feats[i] = (pre_rr, post_rr, local_rr, global_rr)
    return feats


def segment_and_scale_beats(
    signal_125hz_clean: np.ndarray,
    r_peaks: np.ndarray,
    fs: int = TARGET_FS,
) -> BeatSegmentationResult:
    """Segment 10s-normalized beats [R_i : R_i + 1.2*T] and zero-pad to 187 samples."""
    sig = _validate_and_sanitize_signal(signal_125hz_clean, float(fs))
    peaks = np.sort(np.asarray(r_peaks, dtype=np.int64))
    peaks = peaks[(peaks >= 0) & (peaks < sig.size)]

    if peaks.size == 0:
        return BeatSegmentationResult(
            beats=np.empty((0, BEAT_LENGTH), dtype=np.float32),
            r_peaks=np.empty(0, dtype=np.int64),
            nonzero_lengths=np.empty(0, dtype=np.int64),
            window_t_samples=np.empty(0, dtype=np.float32),
            rr_features=np.empty((0, 4), dtype=np.float32),
            signal_125hz_clean=sig,
            fs=fs,
        )

    global_t = (
        float(np.median(np.diff(peaks))) if peaks.size >= 2 else float(DEFAULT_RR_SAMPLES)
    )
    global_t = float(np.clip(global_t, MIN_RR_SAMPLES, MAX_RR_SAMPLES))

    win_samples = max(1, int(round(WINDOW_SECONDS * fs)))
    beats_list: list[np.ndarray] = []
    kept_peaks: list[int] = []
    nz_lengths: list[int] = []
    t_list: list[float] = []

    for win_start in range(0, sig.size, win_samples):
        win_end = min(sig.size, win_start + win_samples)
        w = sig[win_start:win_end]
        w_min = float(np.min(w))
        w_max = float(np.max(w))
        span = w_max - w_min
        if span < 1e-8:
            continue

        win_peaks = peaks[(peaks >= win_start) & (peaks < win_end)]
        if win_peaks.size == 0:
            continue

        if win_peaks.size >= 2:
            t_win = float(np.median(np.diff(win_peaks)))
        else:
            t_win = global_t
        t_win = float(np.clip(t_win, MIN_RR_SAMPLES, MAX_RR_SAMPLES))
        beat_span = min(BEAT_LENGTH, max(1, int(round(RR_WINDOW_MULTIPLIER * t_win))))
        min_required = min(30, max(1, beat_span // 2))

        for rp in win_peaks:
            seg_end = min(sig.size, int(rp) + beat_span)
            seg = sig[int(rp):seg_end]
            if seg.size < min_required:
                continue

            scaled = np.clip((seg - w_min) / span, 0.0, 1.0)
            beat = np.zeros(BEAT_LENGTH, dtype=np.float32)
            beat[: scaled.size] = scaled.astype(np.float32)
            beats_list.append(beat)
            kept_peaks.append(int(rp))
            nz_lengths.append(int(scaled.size))
            t_list.append(t_win)

    if not beats_list:
        return BeatSegmentationResult(
            beats=np.empty((0, BEAT_LENGTH), dtype=np.float32),
            r_peaks=np.empty(0, dtype=np.int64),
            nonzero_lengths=np.empty(0, dtype=np.int64),
            window_t_samples=np.empty(0, dtype=np.float32),
            rr_features=np.empty((0, 4), dtype=np.float32),
            signal_125hz_clean=sig,
            fs=fs,
        )

    kept_arr = np.asarray(kept_peaks, dtype=np.int64)
    rr_feats = _compute_rr_features(kept_arr, float(fs), global_t)
    return BeatSegmentationResult(
        beats=np.stack(beats_list, axis=0),
        r_peaks=kept_arr,
        nonzero_lengths=np.asarray(nz_lengths, dtype=np.int64),
        window_t_samples=np.asarray(t_list, dtype=np.float32),
        rr_features=rr_feats,
        signal_125hz_clean=sig,
        fs=fs,
    )


def preprocess_ecg(
    signal: np.ndarray,
    fs: float,
    r_peaks: np.ndarray | None = None,
) -> BeatSegmentationResult:
    """Run the complete shared ECG preprocessing pipeline for training or inference.

    Args:
        signal: Raw 1D ECG waveform sampled at `fs` Hz.
        fs: Input sampling rate in Hz.
        r_peaks: Optional known R-peak sample indices at the input `fs` rate
            (for example, ground-truth MIT-BIH annotations during dataset
            preparation). When None, R-peaks are detected automatically.
    """
    sig_125 = resample_to_125hz(signal, fs)
    clean_125 = remove_baseline_wander_and_noise(sig_125, fs=float(TARGET_FS))

    if r_peaks is None:
        peaks_125 = detect_r_peaks(clean_125, fs=float(TARGET_FS))
    else:
        raw_peaks = np.asarray(r_peaks, dtype=np.float64)
        peaks_125 = np.round(raw_peaks * TARGET_FS / float(fs)).astype(np.int64)
        peaks_125 = peaks_125[(peaks_125 >= 0) & (peaks_125 < clean_125.size)]

    return segment_and_scale_beats(clean_125, peaks_125, fs=TARGET_FS)


def validate_presegmented_beats(beats: np.ndarray) -> np.ndarray:
    """Validate pre-segmented 187-sample beat array (e.g. Kaggle CSV / sample library)."""
    arr = np.asarray(beats, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2 or arr.shape[1] != BEAT_LENGTH:
        raise ValueError(
            f"Pre-segmented beats must have shape (N, {BEAT_LENGTH}), got {arr.shape}."
        )
    if arr.shape[0] == 0:
        raise ValueError("Beat array cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Beat array contains non-finite values.")

    # Rescale any beat slightly outside [0, 1] rather than silently failing
    out = arr.copy()
    for i in range(out.shape[0]):
        bmin = float(out[i].min())
        bmax = float(out[i].max())
        if bmin < -1e-5 or bmax > 1.0 + 1e-5:
            span = bmax - bmin
            out[i] = (out[i] - bmin) / span if span > 1e-8 else 0.0
    return np.clip(out, 0.0, 1.0)
