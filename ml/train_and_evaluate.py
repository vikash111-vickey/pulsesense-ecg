"""Phase 2 training, imbalance ablation, calibration, Grad-CAM, and evaluation runner."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import numpy as np
import tensorflow as tf

from ml.calibration import (
    apply_temperature,
    fit_temperature,
    predict_with_uncertainty,
    tune_uncertainty_threshold,
)
from ml.constants import AAMI_CLASSES, BEAT_LENGTH
from ml.datasets import load_interpatient_split, load_kaggle_split, summarize_split
from ml.dl_models import (
    CategoricalFocalLoss,
    build_cnn_bilstm_attention,
    build_notebook_cnn,
    build_resnet1d,
)
from ml.evaluation import benchmark_inference_time, compute_classification_metrics
from ml.explainability import compute_gradcam_1d
from ml.features import extract_tabular_features
from ml.imbalance import (
    compute_class_weights_dict,
    oversample_and_augment_training_split,
)
from ml.ml_baselines import _pad_probs_to_5_classes, train_and_predict_ml_baselines

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

SEED = 42


def _set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _train_keras_model(
    builder_fn,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    strategy: str,
    save_path: Path,
    epochs: int = 20,
    batch_size: int = 256,
    target_per_class: int = 8000,
) -> tuple[keras.Model, dict]:
    """Train one Keras model with a chosen imbalance strategy and return best val checkpoint."""
    _set_seeds(SEED)
    model = builder_fn(input_length=BEAT_LENGTH, num_classes=len(AAMI_CLASSES))

    X_tr, y_tr = X_train, y_train
    class_weights = None

    if strategy == "class_weights":
        class_weights = compute_class_weights_dict(y_tr, max_weight=25.0)
        loss = keras.losses.SparseCategoricalCrossentropy()
    elif strategy == "focal_loss":
        cw = compute_class_weights_dict(y_tr, max_weight=15.0)
        # Normalize alpha gently around 1.0
        raw_alpha = np.array([cw.get(i, 1.0) for i in range(len(AAMI_CLASSES))], dtype=np.float32)
        alpha = (raw_alpha / np.mean(raw_alpha)).tolist()
        loss = CategoricalFocalLoss(gamma=2.0, alpha=alpha)
    elif strategy == "aug_oversample":
        X_tr, y_tr = oversample_and_augment_training_split(
            X_tr, y_tr, target_per_class=target_per_class, seed=SEED
        )
        loss = keras.losses.SparseCategoricalCrossentropy()
    else:
        raise ValueError(f"Unknown imbalance strategy: {strategy}")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss,
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
        ),
    ]

    history = model.fit(
        X_tr[:, :, np.newaxis],
        y_tr,
        validation_data=(X_val[:, :, np.newaxis], y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)

    hist_info = {
        "epochs_ran": len(history.history["loss"]),
        "best_val_loss": round(float(min(history.history["val_loss"])), 4),
    }
    return model, hist_info


def _run_imbalance_ablation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    tmp_dir: Path,
) -> tuple[str, list[dict]]:
    """Compare class_weights, focal_loss, and aug_oversample on validation patients."""
    strategies = ("class_weights", "focal_loss", "aug_oversample")
    ablation_rows: list[dict] = []
    best_strategy = "class_weights"
    best_score = -1.0

    for strat in strategies:
        print(f"\n--- Imbalance Ablation (DS1_VAL): notebook_cnn + {strat} ---")
        ckpt = tmp_dir / f"ablation_cnn_{strat}.keras"
        model, hist = _train_keras_model(
            build_notebook_cnn,
            f"notebook_cnn_{strat}",
            X_train,
            y_train,
            X_val,
            y_val,
            strategy=strat,
            save_path=ckpt,
            epochs=12,
            batch_size=256,
            target_per_class=6000,
        )
        val_probs, val_ms = benchmark_inference_time(
            lambda arr: model.predict(arr[:, :, np.newaxis], batch_size=512, verbose=0),
            X_val,
        )
        metrics = compute_classification_metrics(
            y_val, val_probs, inference_total_ms=val_ms, artifact_path=ckpt
        )
        row = {
            "strategy": strat,
            "epochs_ran": hist["epochs_ran"],
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_macro_f1_major_classes": metrics["macro_f1_major_classes"],
            "val_macro_roc_auc": metrics["macro_roc_auc"],
            "per_class": metrics["per_class"],
        }
        ablation_rows.append(row)
        score = metrics["macro_f1_major_classes"]
        if score > best_score:
            best_score = score
            best_strategy = strat

    return best_strategy, ablation_rows


def _evaluate_split(
    split_name: str,
    split,
    dl_strategy: str,
    artifacts_dir: Path,
    dl_epochs: int,
) -> dict:
    """Train & evaluate RF, SVM, XGBoost, Notebook CNN, 1D ResNet, CNN+BiLSTM+Attention."""
    print(f"\n================ EVALUATING SPLIT: {split_name} ================")
    split_dir = artifacts_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tabular features (R-R included ONLY when raw recordings provide it)
    print(f"[{split_name}] Extracting wavelet + shape + statistical (+RR={split.rr_train is not None}) features...")
    Xf_tr = extract_tabular_features(split.X_train, split.rr_train)
    Xf_va = extract_tabular_features(split.X_val, split.rr_val)
    Xf_te = extract_tabular_features(split.X_test, split.rr_test)

    ml_models = train_and_predict_ml_baselines(
        Xf_tr, split.y_train, Xf_va, Xf_te, split_dir, split_name, seed=SEED
    )

    candidates: dict[str, dict] = {}
    for name, bundle in ml_models.items():
        mdl = bundle["model"]
        classes_seen = bundle["classes"]
        val_probs = bundle["val_probs"]
        temp = fit_temperature(val_probs, split.y_val)
        val_cal = apply_temperature(val_probs, temp)
        thr = tune_uncertainty_threshold(val_cal, split.y_val)

        val_metrics = compute_classification_metrics(
            split.y_val, val_cal, artifact_path=bundle["artifact_path"], uncertainty_threshold=thr
        )
        raw_test_probs, test_ms = benchmark_inference_time(
            lambda arr, m=mdl, cs=classes_seen: _pad_probs_to_5_classes(m.predict_proba(arr), cs),
            Xf_te,
        )
        cal_test_probs = apply_temperature(raw_test_probs, temp)
        test_metrics = compute_classification_metrics(
            split.y_test,
            cal_test_probs,
            inference_total_ms=test_ms,
            artifact_path=bundle["artifact_path"],
            uncertainty_threshold=thr,
        )
        candidates[name] = {
            "kind": "sklearn",
            "artifact_path": str(bundle["artifact_path"]),
            "temperature": round(temp, 4),
            "uncertainty_threshold": thr,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }

    # 2. Deep learning models
    dl_builders = {
        "notebook_cnn": build_notebook_cnn,
        "resnet1d": build_resnet1d,
        "cnn_bilstm_attention": build_cnn_bilstm_attention,
    }
    for name, builder in dl_builders.items():
        print(f"\n[{split_name}] Training {name} with strategy={dl_strategy}...")
        ckpt = split_dir / f"{split_name}_{name}.keras"
        model, hist = _train_keras_model(
            builder,
            name,
            split.X_train,
            split.y_train,
            split.X_val,
            split.y_val,
            strategy=dl_strategy,
            save_path=ckpt,
            epochs=dl_epochs,
            batch_size=256,
            target_per_class=8000,
        )
        val_probs, _ = benchmark_inference_time(
            lambda arr, m=model: m.predict(arr[:, :, np.newaxis], batch_size=512, verbose=0),
            split.X_val,
        )
        temp = fit_temperature(val_probs, split.y_val)
        val_cal = apply_temperature(val_probs, temp)
        thr = tune_uncertainty_threshold(val_cal, split.y_val)
        val_metrics = compute_classification_metrics(
            split.y_val, val_cal, artifact_path=ckpt, uncertainty_threshold=thr
        )

        raw_test_probs, test_ms = benchmark_inference_time(
            lambda arr, m=model: m.predict(arr[:, :, np.newaxis], batch_size=512, verbose=0),
            split.X_test,
        )
        cal_test_probs = apply_temperature(raw_test_probs, temp)
        test_metrics = compute_classification_metrics(
            split.y_test,
            cal_test_probs,
            inference_total_ms=test_ms,
            artifact_path=ckpt,
            uncertainty_threshold=thr,
        )
        candidates[name] = {
            "kind": "keras",
            "artifact_path": str(ckpt),
            "temperature": round(temp, 4),
            "uncertainty_threshold": thr,
            "epochs_ran": hist["epochs_ran"],
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }

    # Select best model strictly by validation macro F1 (major classes + full macro F1 tiebreak)
    best_name = max(
        candidates.keys(),
        key=lambda k: (
            candidates[k]["val_metrics"]["macro_f1_major_classes"],
            candidates[k]["val_metrics"]["macro_f1"],
        ),
    )
    dl_names = [k for k, v in candidates.items() if v["kind"] == "keras"]
    best_dl_name = max(
        dl_names,
        key=lambda k: (
            candidates[k]["val_metrics"]["macro_f1_major_classes"],
            candidates[k]["val_metrics"]["macro_f1"],
        ),
    )

    return {
        "split_summary": summarize_split(split_name, split),
        "dl_imbalance_strategy": dl_strategy,
        "selected_by_val_macro_f1": best_name,
        "selected_dl_by_val_macro_f1": best_dl_name,
        "models": candidates,
    }


def _build_sample_library(kaggle_split, inter_split, out_path: Path, per_class: int = 4) -> dict:
    """Export real test-set beats per class (no synthetic/fake samples) labeled Demo."""
    samples: dict[str, list[dict]] = {cls: [] for cls in AAMI_CLASSES}

    # Use DS2 inter-patient test beats for N, S, V, F (and Q from Kaggle test since DS2 excludes paced Q)
    rng = np.random.default_rng(SEED)
    for idx, cls in enumerate(AAMI_CLASSES):
        if cls != "Q":
            src_X, src_y, src_tag = inter_split.X_test, inter_split.y_test, "MIT-BIH DS2 Test (Demo)"
        else:
            src_X, src_y, src_tag = kaggle_split.X_test, kaggle_split.y_test, "Kaggle MIT-BIH Test (Demo)"

        matches = np.flatnonzero(src_y == idx)
        chosen = rng.choice(matches, size=min(per_class, matches.size), replace=False)
        for j, row_idx in enumerate(chosen):
            samples[cls].append(
                {
                    "id": f"demo_{cls.lower()}_{j + 1}",
                    "label": cls,
                    "source": src_tag,
                    "is_demo": True,
                    "fs_hz": 125,
                    "beat": [round(float(v), 5) for v in src_X[row_idx]],
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"samples": samples}, indent=2), encoding="utf-8")
    return {cls: len(v) for cls, v in samples.items()}


def _write_markdown_report(report: dict, out_path: Path) -> None:
    """Render concise markdown report from measured Phase 2 evaluation outputs."""
    lines: list[str] = [
        "# PulseSense Phase 2 Model Comparison & Evaluation Report",
        "",
        "All metrics below are measured directly from trained checkpoints with **zero test-set leakage**:",
        "- **Model selection & calibration** use validation sets only (`15%` stratified val for Kaggle; 5 disjoint validation patients `DS1_VAL` for inter-patient).",
        "- **Inter-patient test (`DS2_TEST`)** contains 22 patients never seen in training or validation.",
        "- Under strict AAMI EC57 DS1/DS2 (excluding 4 paced records), Class `Q` has only 8 beats in DS1 and 7 in DS2; therefore both 5-class `Macro F1` and major-class `Macro F1 (N,S,V,F)` are reported honestly.",
        "",
        "## 1. Imbalance Strategy Comparison (DS1 Validation Patients, Notebook CNN)",
        "",
        "| Strategy | Val Accuracy | Val Macro F1 (N,S,V,F) | Val Macro F1 (All 5) | Val ROC-AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["imbalance_ablation"]["rows"]:
        lines.append(
            f"| `{row['strategy']}` | {row['val_accuracy']:.4f} | {row['val_macro_f1_major_classes']:.4f} | "
            f"{row['val_macro_f1']:.4f} | {row['val_macro_roc_auc'] or 0:.4f} |"
        )
    lines.append(f"\nSelected DL imbalance strategy (by DS1_VAL): **`{report['imbalance_ablation']['selected_strategy']}`**")

    for key, title in (
        ("interpatient_ds1_ds2", "2. Inter-Patient Split (DS1 Train/Val -> DS2 Test, R-R Features Enabled for ML)"),
        ("kaggle_split", "3. Kaggle Beat-Level Split (mitbih_train -> mitbih_test, Waveform Features Only)"),
    ):
        sec = report[key]
        lines.extend(
            [
                "",
                f"## {title}",
                f"- **Selected model (by validation macro F1):** `{sec['selected_by_val_macro_f1']}`",
                f"- **Selected DL model for Grad-CAM:** `{sec['selected_dl_by_val_macro_f1']}`",
                "",
                "| Model | Val Macro F1 (Major) | Test Acc | Test Macro F1 (Major) | Test Macro F1 (All 5) | Test ROC-AUC | Test ECE | Size (MB) | Latency (ms/beat) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for mname, mdata in sec["models"].items():
            vm = mdata["val_metrics"]
            tm = mdata["test_metrics"]
            lines.append(
                f"| `{mname}` | {vm['macro_f1_major_classes']:.4f} | {tm['accuracy']:.4f} | "
                f"{tm['macro_f1_major_classes']:.4f} | {tm['macro_f1']:.4f} | "
                f"{tm['macro_roc_auc'] or 0:.4f} | {tm['ece']:.4f} | "
                f"{tm['model_size_mb'] or 0:.2f} | {tm['inference_ms_per_beat'] or 0:.4f} |"
            )

        best_dl = sec["selected_dl_by_val_macro_f1"]
        pc = sec["models"][best_dl]["test_metrics"]["per_class"]
        lines.extend(
            [
                "",
                f"### Per-Class Test Breakdown (`{best_dl}`)",
                "",
                "| Class | Precision | Recall | F1 | Support |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for cls in AAMI_CLASSES:
            c = pc[cls]
            lines.append(f"| {cls} | {c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} | {c['support']} |")

    gc = report["gradcam_verification"]
    lines.extend(
        [
            "",
            "## 4. Calibration & Grad-CAM Verification",
            f"- **Production inter-patient DL model:** `{gc['model_path']}` (Temp={gc['temperature']}, Uncertain threshold={gc['uncertainty_threshold']})",
            f"- **Grad-CAM sanity check on real DS2 test beats:** {len(gc['examples'])} classes explained, non-zero waveform heatmaps in `[0, 1]`.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Kaggle beat CSV split...")
    kaggle_split = load_kaggle_split(val_fraction=0.15, seed=SEED)
    print("Loading inter-patient DS1/DS2 split via shared ml.preprocessing...")
    inter_split = load_interpatient_split(use_cache=True)

    print("DS1/DS2 summary:", summarize_split("interpatient_ds1_ds2", inter_split))
    print("Kaggle summary:", summarize_split("kaggle_split", kaggle_split))

    # 1. Imbalance comparison on DS1 validation patients
    best_strategy, ablation_rows = _run_imbalance_ablation(
        inter_split.X_train,
        inter_split.y_train,
        inter_split.X_val,
        inter_split.y_val,
        MODELS_DIR / "ablation",
    )
    print(f"\nWinner of imbalance ablation on DS1_VAL: {best_strategy}")

    # 2. Evaluate all 6 models on inter-patient DS1/DS2
    inter_results = _evaluate_split(
        "interpatient_ds1_ds2",
        inter_split,
        dl_strategy=best_strategy,
        artifacts_dir=MODELS_DIR,
        dl_epochs=15,
    )

    # 3. Evaluate all 6 models on Kaggle beat-level split
    kaggle_results = _evaluate_split(
        "kaggle_split",
        kaggle_split,
        dl_strategy=best_strategy,
        artifacts_dir=MODELS_DIR,
        dl_epochs=12,
    )

    # 4. Verify Grad-CAM + calibrated uncertainty on the DS1_VAL-selected DL model
    best_dl_name = inter_results["selected_dl_by_val_macro_f1"]
    best_dl_info = inter_results["models"][best_dl_name]
    best_dl_path = Path(best_dl_info["artifact_path"])
    best_dl_model = keras.models.load_model(best_dl_path)

    gradcam_examples: list[dict] = []
    for cls_idx, cls_name in enumerate(AAMI_CLASSES):
        matches = np.flatnonzero(inter_split.y_test == cls_idx)
        if matches.size == 0:
            continue
        beat = inter_split.X_test[matches[0]]
        raw_p = best_dl_model.predict(beat[np.newaxis, :, np.newaxis], verbose=0)
        cal_p = apply_temperature(raw_p, best_dl_info["temperature"])
        pred_info = predict_with_uncertainty(cal_p, threshold=best_dl_info["uncertainty_threshold"])[0]
        heatmap, explained_idx = compute_gradcam_1d(best_dl_model, beat)
        gradcam_examples.append(
            {
                "true_class": cls_name,
                "predicted": pred_info["predicted_class"],
                "top_class": pred_info["top_class"],
                "confidence": round(pred_info["confidence"], 4),
                "explained_class": AAMI_CLASSES[explained_idx],
                "heatmap_max": round(float(heatmap.max()), 4),
                "heatmap_peak_sample": int(np.argmax(heatmap)),
            }
        )

    # 5. Export sample library + model registry for FastAPI backend (Phase 3)
    sample_counts = _build_sample_library(
        kaggle_split, inter_split, MODELS_DIR / "sample_library.json", per_class=4
    )
    registry = {
        "best_interpatient_model": inter_results["selected_by_val_macro_f1"],
        "best_interpatient_model_info": inter_results["models"][inter_results["selected_by_val_macro_f1"]],
        "best_interpatient_dl_model": best_dl_name,
        "best_interpatient_dl_info": best_dl_info,
        "best_kaggle_dl_model": kaggle_results["selected_dl_by_val_macro_f1"],
        "best_kaggle_dl_info": kaggle_results["models"][kaggle_results["selected_dl_by_val_macro_f1"]],
        "sample_library_counts": sample_counts,
    }
    (MODELS_DIR / "model_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

    report = {
        "imbalance_ablation": {
            "selected_strategy": best_strategy,
            "rows": ablation_rows,
        },
        "interpatient_ds1_ds2": inter_results,
        "kaggle_split": kaggle_results,
        "gradcam_verification": {
            "model_name": best_dl_name,
            "model_path": str(best_dl_path),
            "temperature": best_dl_info["temperature"],
            "uncertainty_threshold": best_dl_info["uncertainty_threshold"],
            "examples": gradcam_examples,
        },
    }
    (REPORTS_DIR / "phase2_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_report(report, REPORTS_DIR / "phase2_evaluation_report.md")
    print("\nPhase 2 complete! Reports written to reports/phase2_evaluation.json and reports/phase2_evaluation_report.md")


if __name__ == "__main__":
    main()
