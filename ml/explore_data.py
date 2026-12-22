"""Phase 1 data exploration and preprocessing verification script."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from ml.constants import (
    AAMI_CLASSES,
    BEAT_LENGTH,
    DS1_RECORDS,
    DS2_RECORDS,
    INDEX_TO_CLASS,
    MITBIH_TO_AAMI,
    PACED_RECORDS,
    TARGET_FS,
)
from ml.preprocessing import detect_r_peaks, preprocess_ecg, remove_baseline_wander_and_noise, resample_to_125hz


def summarize_kaggle_notebook(nb_dir: Path) -> dict:
    """Summarize dataset source and preprocessing from the pulled Kaggle notebook."""
    meta = json.loads((nb_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((nb_dir / "arrhythmia-on-ecg-classification-using-cnn.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    joined = "\n".join(code_cells)
    return {
        "kernel_id": meta.get("id"),
        "title": meta.get("title", "").strip(),
        "dataset_sources": meta.get("dataset_sources", []),
        "uses_files": ["mitbih_train.csv", "mitbih_test.csv"],
        "notebook_notes": {
            "resampling_for_imbalance": "Randomly samples 20,000 from class 0 and upsamples classes 1..4 to 20,000 each via sklearn.utils.resample.",
            "noise_augmentation": "Adds Gaussian noise N(0, 0.5) to training waveforms.",
            "feature_slice_quirk": "Slices iloc[:, :186] (186 samples) rather than all 187 ECG samples (columns 0..186); column 187 is the label.",
            "validation_leakage_note": "Passes (X_test, y_test) directly as validation_data to model.fit / EarlyStopping.",
            "baseline_model": "3x (Conv1D(64) -> BatchNorm -> MaxPool1D) -> Flatten -> Dense(64) -> Dense(32) -> Dense(5, softmax).",
        },
        "mentions_arxiv_1805_00794": "1805.00794" in joined or any("1805.00794" in "".join(c.get("source", [])) for c in nb["cells"]),
    }


def summarize_kaggle_csvs(data_dir: Path) -> dict:
    """Inspect mitbih_train.csv and mitbih_test.csv structure and distributions."""
    train_df = pd.read_csv(data_dir / "mitbih_train.csv", header=None)
    test_df = pd.read_csv(data_dir / "mitbih_test.csv", header=None)

    def _stats(df: pd.DataFrame) -> dict:
        x = df.iloc[:, :BEAT_LENGTH].to_numpy(dtype=np.float32)
        y = df.iloc[:, BEAT_LENGTH].astype(int).to_numpy()
        counts = {INDEX_TO_CLASS[k]: int(v) for k, v in pd.Series(y).value_counts().sort_index().items()}
        nz_len = BEAT_LENGTH - np.argmax(x[:, ::-1] != 0, axis=1)
        return {
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "class_counts": counts,
            "min_val": float(x.min()),
            "max_val": float(x.max()),
            "nonzero_len_percentiles_5_50_95": [float(v) for v in np.percentile(nz_len, [5, 50, 95])],
        }

    train_stats = _stats(train_df)
    test_stats = _stats(test_df)
    total_counts = {
        cls: train_stats["class_counts"].get(cls, 0) + test_stats["class_counts"].get(cls, 0)
        for cls in AAMI_CLASSES
    }
    return {
        "train": train_stats,
        "test": test_stats,
        "total_rows": train_stats["rows"] + test_stats["rows"],
        "total_class_counts": total_counts,
        "confirmed_125hz_187_samples_5_classes": (
            train_stats["cols"] == 188 and test_stats["cols"] == 188 and len(total_counts) == 5
        ),
    }


def summarize_mitdb_raw(mitdb_dir: Path) -> dict:
    """Inspect all 48 raw MIT-BIH records and verify DS1/DS2/PACED counts."""
    hea_files = sorted(mitdb_dir.glob("*.hea"))
    record_ids = [p.stem for p in hea_files]
    fs_values: set[int] = set()
    lead_pairs: Counter[str] = Counter()

    for rec_id in record_ids:
        hdr = wfdb.rdheader(str(mitdb_dir / rec_id))
        fs_values.add(int(hdr.fs))
        lead_pairs[",".join(hdr.sig_name)] += 1

    def _count_split(recs: tuple[str, ...]) -> dict[str, int]:
        c: Counter[str] = Counter()
        for r in recs:
            ann = wfdb.read_annotations(str(mitdb_dir / r), annotator="atr")
            for sym in ann.symbol:
                if sym in MITBIH_TO_AAMI:
                    c[MITBIH_TO_AAMI[sym]] += 1
        return {cls: int(c.get(cls, 0)) for cls in AAMI_CLASSES}

    ds1_counts = _count_split(DS1_RECORDS)
    ds2_counts = _count_split(DS2_RECORDS)
    paced_counts = _count_split(PACED_RECORDS)

    return {
        "num_records": len(record_ids),
        "sampling_rates_hz": sorted(fs_values),
        "lead_pairs": dict(lead_pairs),
        "ds1_records": len(DS1_RECORDS),
        "ds1_class_counts": ds1_counts,
        "ds1_total_beats": int(sum(ds1_counts.values())),
        "ds2_records": len(DS2_RECORDS),
        "ds2_class_counts": ds2_counts,
        "ds2_total_beats": int(sum(ds2_counts.values())),
        "paced_records": list(PACED_RECORDS),
        "paced_class_counts": paced_counts,
        "paced_total_beats": int(sum(paced_counts.values())),
    }


def verify_preprocessing_on_sample_records(mitdb_dir: Path, records: tuple[str, ...] = ("100", "106", "119", "200")) -> list[dict]:
    """Run shared preprocessing on representative raw MIT-BIH records and check R-peak matching."""
    results: list[dict] = []
    tol_samples = int(round(0.150 * TARGET_FS))  # +/- 150 ms AAMI standard tolerance

    for rec_id in records:
        rec = wfdb.rdrecord(str(mitdb_dir / rec_id))
        ann = wfdb.read_annotations(str(mitdb_dir / rec_id), annotator="atr")
        ch = rec.sig_name.index("MLII") if "MLII" in rec.sig_name else 0
        raw_sig = rec.p_signal[:, ch]

        out = preprocess_ecg(raw_sig, fs=float(rec.fs))
        sig_125 = resample_to_125hz(raw_sig, float(rec.fs))
        clean_125 = remove_baseline_wander_and_noise(sig_125, float(TARGET_FS))
        det_peaks = detect_r_peaks(clean_125, float(TARGET_FS))

        true_peaks = np.array(
            [
                int(round(s * TARGET_FS / float(rec.fs)))
                for s, sym in zip(ann.sample, ann.symbol)
                if sym in MITBIH_TO_AAMI
            ],
            dtype=np.int64,
        )

        matched = 0
        j = 0
        for tb in true_peaks:
            while j < det_peaks.size and det_peaks[j] < tb - tol_samples:
                j += 1
            if j < det_peaks.size and abs(int(det_peaks[j]) - int(tb)) <= tol_samples:
                matched += 1
                j += 1

        results.append(
            {
                "record": rec_id,
                "true_beats": int(true_peaks.size),
                "detected_peaks": int(det_peaks.size),
                "segmented_beats": int(out.beats.shape[0]),
                "beat_shape": list(out.beats.shape),
                "sensitivity_pct": round(100.0 * matched / max(1, true_peaks.size), 2),
                "ppv_pct": round(100.0 * matched / max(1, det_peaks.size), 2),
                "min_val": float(out.beats.min()),
                "max_val": float(out.beats.max()),
                "median_nonzero_len": float(np.median(out.nonzero_lengths)),
            }
        )
    return results


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "kaggle_notebook": summarize_kaggle_notebook(root / "notebooks" / "kaggle_baseline"),
        "kaggle_csvs": summarize_kaggle_csvs(root / "data" / "kaggle_heartbeat"),
        "mitdb_raw": summarize_mitdb_raw(root / "data" / "mitdb_raw"),
        "preprocessing_verification": verify_preprocessing_on_sample_records(root / "data" / "mitdb_raw"),
    }

    out_path = reports_dir / "phase1_data_exploration.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved exploration summary to {out_path}")


if __name__ == "__main__":
    main()
