"""Tests proving shared preprocessing matches dataset specification and train==inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import wfdb
from scipy.signal import resample_poly

from ml.constants import BEAT_LENGTH, MITBIH_TO_AAMI, TARGET_FS
from ml.preprocessing import (
    detect_r_peaks,
    preprocess_ecg,
    remove_baseline_wander_and_noise,
    resample_to_125hz,
    validate_presegmented_beats,
)

MITDB_DIR = Path(__file__).resolve().parent.parent / "data" / "mitdb_raw"


def _make_synthetic_ecg(fs: float = 250.0, duration_s: float = 20.0, bpm: float = 75.0) -> tuple[np.ndarray, np.ndarray]:
    """Generate a clean synthetic QRS pulse train for deterministic unit tests."""
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=np.float64) / fs
    sig = np.zeros(n, dtype=np.float64)

    rr_s = 60.0 / bpm
    peak_times = np.arange(0.5, duration_s - 0.5, rr_s)
    for pt in peak_times:
        # Sharp R-peak + smaller P and T waves
        sig += 1.2 * np.exp(-0.5 * ((t - pt) / 0.012) ** 2)
        sig -= 0.25 * np.exp(-0.5 * ((t - (pt + 0.028)) / 0.014) ** 2)
        sig += 0.15 * np.exp(-0.5 * ((t - (pt - 0.16)) / 0.030) ** 2)
        sig += 0.28 * np.exp(-0.5 * ((t - (pt + 0.24)) / 0.045) ** 2)
    return sig, np.round(peak_times * fs).astype(np.int64)


def test_training_and_inference_preprocessing_match_exactly() -> None:
    """Prove calling shared preprocess_ecg from training and inference is bit-for-bit identical."""
    if (MITDB_DIR / "100.hea").exists():
        rec = wfdb.rdrecord(str(MITDB_DIR / "100"), sampfrom=0, sampto=360 * 30)
        raw_sig = rec.p_signal[:, 0]
        fs = float(rec.fs)
    else:
        raw_sig, _ = _make_synthetic_ecg(fs=360.0, duration_s=30.0)
        fs = 360.0

    # Simulated training-pipeline extraction (using shared preprocess_ecg)
    train_res = preprocess_ecg(raw_sig.copy(), fs=fs)

    # Simulated API / CSV inference extraction (from serialized float list)
    csv_roundtrip = np.asarray([float(v) for v in raw_sig], dtype=np.float64)
    infer_res = preprocess_ecg(csv_roundtrip, fs=fs)

    assert train_res.beats.shape == infer_res.beats.shape
    assert train_res.beats.shape[1] == BEAT_LENGTH
    assert train_res.fs == TARGET_FS
    np.testing.assert_array_equal(train_res.r_peaks, infer_res.r_peaks)
    np.testing.assert_allclose(train_res.beats, infer_res.beats, atol=1e-12)
    np.testing.assert_allclose(train_res.rr_features, infer_res.rr_features, atol=1e-12)


def test_beat_scaling_and_zero_padding_contract() -> None:
    """Verify [0, 1] scaling, 1.2*T beat length, and trailing zeros up to 187."""
    sig, _ = _make_synthetic_ecg(fs=125.0, duration_s=20.0, bpm=75.0)  # T = 100, 1.2*T = 120
    res = preprocess_ecg(sig, fs=125.0)

    assert res.beats.ndim == 2
    assert res.beats.shape[1] == BEAT_LENGTH
    assert res.beats.shape[0] >= 20
    assert float(res.beats.min()) >= 0.0
    assert float(res.beats.max()) <= 1.0

    for i in range(res.beats.shape[0]):
        nz = int(res.nonzero_lengths[i])
        expected_len = min(BEAT_LENGTH, int(round(1.2 * float(res.window_t_samples[i]))))
        assert abs(nz - expected_len) <= 1
        # Trailing samples beyond nonzero_lengths must be exact zero padding
        assert np.all(res.beats[i, nz:] == 0.0)
        # Peak should be near start of beat window (index 0..2)
        assert float(res.beats[i, :3].max()) >= 0.85


def test_resampling_invariance_across_sampling_rates() -> None:
    """Verify 500 Hz, 250 Hz, and 125 Hz representations produce consistent beats."""
    sig_500, _ = _make_synthetic_ecg(fs=500.0, duration_s=20.0, bpm=72.0)
    sig_250 = resample_poly(sig_500, 1, 2)
    sig_125 = resample_to_125hz(sig_500, fs=500.0)

    res_500 = preprocess_ecg(sig_500, fs=500.0)
    res_250 = preprocess_ecg(sig_250, fs=250.0)
    res_125 = preprocess_ecg(sig_125, fs=125.0)

    assert res_500.beats.shape == res_250.beats.shape == res_125.beats.shape
    # Cosine similarity of corresponding beats > 0.99
    for b500, b125 in zip(res_500.beats, res_125.beats):
        cos = float(np.dot(b500, b125) / (np.linalg.norm(b500) * np.linalg.norm(b125) + 1e-12))
        assert cos > 0.99


def test_baseline_wander_and_50hz_noise_removal() -> None:
    """Verify 0.25 Hz baseline drift and 50 Hz mains interference are suppressed."""
    sig_clean, _ = _make_synthetic_ecg(fs=125.0, duration_s=20.0, bpm=70.0)
    t = np.arange(sig_clean.size, dtype=np.float64) / 125.0
    drift = 1.5 * np.sin(2.0 * np.pi * 0.25 * t)
    hum_50hz = 0.25 * np.sin(2.0 * np.pi * 50.0 * t)

    res_clean = preprocess_ecg(sig_clean, fs=125.0)
    res_noisy = preprocess_ecg(sig_clean + drift + hum_50hz, fs=125.0)

    assert abs(res_clean.beats.shape[0] - res_noisy.beats.shape[0]) <= 1
    n = min(res_clean.beats.shape[0], res_noisy.beats.shape[0])
    corrs = [
        float(np.corrcoef(res_clean.beats[i], res_noisy.beats[i])[0, 1])
        for i in range(n)
    ]
    assert float(np.median(corrs)) > 0.95


@pytest.mark.skipif(not (MITDB_DIR / "100.hea").exists(), reason="Raw MIT-BIH dataset not present")
def test_mitdb_r_peak_detection_accuracy() -> None:
    """Verify R-peak detector achieves >=97% sensitivity and >=98% PPV on MIT-BIH records."""
    tol = int(round(0.150 * TARGET_FS))
    for rec_id in ("100", "106", "119", "200"):
        rec = wfdb.rdrecord(str(MITDB_DIR / rec_id))
        ann = wfdb.read_annotations(str(MITDB_DIR / rec_id), annotator="atr")
        ch = rec.sig_name.index("MLII") if "MLII" in rec.sig_name else 0
        sig_125 = resample_to_125hz(rec.p_signal[:, ch], float(rec.fs))
        clean_125 = remove_baseline_wander_and_noise(sig_125, float(TARGET_FS))
        det = detect_r_peaks(clean_125, float(TARGET_FS))
        true_peaks = [
            int(round(s * TARGET_FS / float(rec.fs)))
            for s, sym in zip(ann.sample, ann.symbol)
            if sym in MITBIH_TO_AAMI
        ]
        matched = 0
        j = 0
        for tb in true_peaks:
            while j < det.size and det[j] < tb - tol:
                j += 1
            if j < det.size and abs(int(det[j]) - tb) <= tol:
                matched += 1
                j += 1
        sens = matched / len(true_peaks)
        ppv = matched / det.size
        assert sens >= 0.97, f"Record {rec_id} sensitivity too low: {sens:.4f}"
        assert ppv >= 0.98, f"Record {rec_id} PPV too low: {ppv:.4f}"


def test_validation_and_edge_cases() -> None:
    """Ensure invalid inputs raise clear errors and flatlines return zero beats cleanly."""
    with pytest.raises(ValueError):
        preprocess_ecg(np.array([]), fs=125.0)
    with pytest.raises(ValueError):
        preprocess_ecg(np.array([0.0, 1.0, 0.0]), fs=-10.0)
    with pytest.raises(ValueError):
        preprocess_ecg(np.array([[1.0, 2.0], [3.0, 4.0]]), fs=125.0)

    flat = np.ones(1250, dtype=np.float64) * 3.3
    res_flat = preprocess_ecg(flat, fs=125.0)
    assert res_flat.beats.shape == (0, BEAT_LENGTH)

    # Pre-segmented validation
    valid = validate_presegmented_beats(np.linspace(0, 1, BEAT_LENGTH, dtype=np.float32))
    assert valid.shape == (1, BEAT_LENGTH)
    with pytest.raises(ValueError):
        validate_presegmented_beats(np.zeros((2, 100), dtype=np.float32))
