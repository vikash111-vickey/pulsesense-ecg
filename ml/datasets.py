"""Dataset loaders for Kaggle beat CSVs and raw MIT-BIH inter-patient DS1/DS2 splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from ml.constants import (
    AAMI_CLASSES,
    BEAT_LENGTH,
    CLASS_TO_INDEX,
    DS1_RECORDS,
    DS2_RECORDS,
    MITBIH_TO_AAMI,
    TARGET_FS,
)
from ml.preprocessing import preprocess_ecg

ROOT_DIR = Path(__file__).resolve().parent.parent
KAGGLE_DIR = ROOT_DIR / "data" / "kaggle_heartbeat"
MITDB_DIR = ROOT_DIR / "data" / "mitdb_raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# Patient-level split of DS1 (22 records -> 17 train patients, 5 validation patients)
# Keeps record 208 (373 F beats) in DS1_TRAIN while retaining N/S/V/F coverage in DS1_VAL.
DS1_TRAIN_RECORDS: tuple[str, ...] = (
    "101", "106", "108", "109", "112", "115", "116", "119", "122",
    "201", "203", "207", "208", "209", "215", "220", "230",
)
DS1_VAL_RECORDS: tuple[str, ...] = ("114", "118", "124", "205", "223")


@dataclass(frozen=True)
class SplitData:
    """Container for train / val / test splits."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    rr_train: np.ndarray | None = None
    rr_val: np.ndarray | None = None
    rr_test: np.ndarray | None = None


def load_kaggle_split(
    val_fraction: float = 0.15,
    seed: int = 42,
    data_dir: Path = KAGGLE_DIR,
) -> SplitData:
    """Load Kaggle MIT-BIH CSVs with a stratified train/val split (no test leakage)."""
    from sklearn.model_selection import StratifiedShuffleSplit

    train_df = pd.read_csv(data_dir / "mitbih_train.csv", header=None)
    test_df = pd.read_csv(data_dir / "mitbih_test.csv", header=None)

    X_full = train_df.iloc[:, :BEAT_LENGTH].to_numpy(dtype=np.float32)
    y_full = train_df.iloc[:, BEAT_LENGTH].astype(np.int64).to_numpy()

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    tr_idx, val_idx = next(splitter.split(X_full, y_full))

    X_test = test_df.iloc[:, :BEAT_LENGTH].to_numpy(dtype=np.float32)
    y_test = test_df.iloc[:, BEAT_LENGTH].astype(np.int64).to_numpy()

    return SplitData(
        X_train=X_full[tr_idx],
        y_train=y_full[tr_idx],
        X_val=X_full[val_idx],
        y_val=y_full[val_idx],
        X_test=X_test,
        y_test=y_test,
        rr_train=None,
        rr_val=None,
        rr_test=None,
    )


def _extract_records_with_shared_preprocessing(
    records: tuple[str, ...],
    mitdb_dir: Path = MITDB_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract aligned beats, AAMI labels, and R-R features using shared preprocess_ecg."""
    beats_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    rr_all: list[np.ndarray] = []

    for rec_id in records:
        rec = wfdb.rdrecord(str(mitdb_dir / rec_id))
        ann = wfdb.read_annotations(str(mitdb_dir / rec_id), annotator="atr")
        ch = rec.sig_name.index("MLII") if "MLII" in rec.sig_name else 0
        raw_sig = rec.p_signal[:, ch]

        beat_samples: list[int] = []
        beat_labels: list[int] = []
        for smp, sym in zip(ann.sample, ann.symbol):
            if sym in MITBIH_TO_AAMI:
                beat_samples.append(int(smp))
                beat_labels.append(CLASS_TO_INDEX[MITBIH_TO_AAMI[sym]])

        if not beat_samples:
            continue

        ann_peaks_fs = np.asarray(beat_samples, dtype=np.int64)
        ann_labels = np.asarray(beat_labels, dtype=np.int64)

        res = preprocess_ecg(raw_sig, fs=float(rec.fs), r_peaks=ann_peaks_fs)

        # Map kept 125 Hz R-peaks back to their exact annotation label
        expected_125 = np.round(ann_peaks_fs.astype(np.float64) * TARGET_FS / float(rec.fs)).astype(np.int64)
        # Keep only annotations whose 125 Hz index landed in res.r_peaks
        kept_mask = np.isin(expected_125, res.r_peaks)
        # Handle rare duplicate 125 Hz collisions deterministically by exact index match
        peak_to_label: dict[int, int] = {}
        for p125, lbl in zip(expected_125, ann_labels):
            peak_to_label.setdefault(int(p125), int(lbl))
        matched_labels = np.asarray([peak_to_label[int(p)] for p in res.r_peaks], dtype=np.int64)

        beats_all.append(res.beats)
        labels_all.append(matched_labels)
        rr_all.append(res.rr_features)

    return (
        np.concatenate(beats_all, axis=0),
        np.concatenate(labels_all, axis=0),
        np.concatenate(rr_all, axis=0),
    )


def load_interpatient_split(
    use_cache: bool = True,
    mitdb_dir: Path = MITDB_DIR,
    cache_path: Path = PROCESSED_DIR / "ds1_ds2_125hz.npz",
) -> SplitData:
    """Load patient-disjoint DS1 (train/val patients) and DS2 (test patients)."""
    if use_cache and cache_path.exists():
        data = np.load(cache_path)
        return SplitData(
            X_train=data["X_train"],
            y_train=data["y_train"],
            X_val=data["X_val"],
            y_val=data["y_val"],
            X_test=data["X_test"],
            y_test=data["y_test"],
            rr_train=data["rr_train"],
            rr_val=data["rr_val"],
            rr_test=data["rr_test"],
        )

    assert set(DS1_TRAIN_RECORDS).isdisjoint(DS1_VAL_RECORDS)
    assert set(DS1_RECORDS).isdisjoint(DS2_RECORDS)

    X_tr, y_tr, rr_tr = _extract_records_with_shared_preprocessing(DS1_TRAIN_RECORDS, mitdb_dir)
    X_va, y_va, rr_va = _extract_records_with_shared_preprocessing(DS1_VAL_RECORDS, mitdb_dir)
    X_te, y_te, rr_te = _extract_records_with_shared_preprocessing(DS2_RECORDS, mitdb_dir)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_test=X_te,
        y_test=y_te,
        rr_train=rr_tr,
        rr_val=rr_va,
        rr_test=rr_te,
    )
    return SplitData(
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_test=X_te,
        y_test=y_te,
        rr_train=rr_tr,
        rr_val=rr_va,
        rr_test=rr_te,
    )


def summarize_split(name: str, split: SplitData) -> dict:
    """Return class counts per train/val/test partition."""
    def _cnt(y: np.ndarray) -> dict[str, int]:
        vals, cnts = np.unique(y, return_counts=True)
        d = {int(v): int(c) for v, c in zip(vals, cnts)}
        return {cls: d.get(i, 0) for i, cls in enumerate(AAMI_CLASSES)}

    return {
        "name": name,
        "train": _cnt(split.y_train),
        "val": _cnt(split.y_val),
        "test": _cnt(split.y_test),
        "has_rr_features": split.rr_train is not None,
    }
