"""Model registry loader, calibrated ECG classification, and Grad-CAM service."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import numpy as np

from ml.calibration import apply_temperature, predict_with_uncertainty
from ml.constants import (
    AAMI_CLASSES,
    BEAT_LENGTH,
    CLASS_EXPLANATIONS,
    SCOPE_LIMITATION_NOTE,
    TARGET_FS,
)
import ml.dl_models  # noqa: F401  (registers AttentionPooling1D & CategoricalFocalLoss)
from ml.explainability import compute_gradcam_batch
from ml.features import extract_tabular_features
from ml.ml_baselines import _pad_probs_to_5_classes
from ml.preprocessing import preprocess_ecg, validate_presegmented_beats

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"


class InferenceService:
    """Singleton service holding trained inter-patient and Kaggle models."""

    def __init__(self) -> None:
        registry_path = MODELS_DIR / "model_registry.json"
        if not registry_path.exists():
            raise RuntimeError(f"Missing model registry at {registry_path}. Run Phase 2 first.")
        self.registry = json.loads(registry_path.read_text(encoding="utf-8"))

        inter_info = self.registry["best_interpatient_model_info"]
        self.inter_name: str = self.registry["best_interpatient_model"]
        self.inter_temp: float = float(inter_info["temperature"])
        self.inter_thr: float = float(inter_info["uncertainty_threshold"])
        self.inter_model = joblib.load(inter_info["artifact_path"])

        inter_dl_info = self.registry["best_interpatient_dl_info"]
        self.inter_dl_name: str = self.registry["best_interpatient_dl_model"]
        self.inter_dl_temp: float = float(inter_dl_info["temperature"])
        self.inter_dl_thr: float = float(inter_dl_info["uncertainty_threshold"])
        self.inter_dl_model = keras.models.load_model(inter_dl_info["artifact_path"], compile=False)

        kag_dl_info = self.registry["best_kaggle_dl_info"]
        self.kag_dl_name: str = self.registry["best_kaggle_dl_model"]
        self.kag_dl_temp: float = float(kag_dl_info["temperature"])
        self.kag_dl_thr: float = float(kag_dl_info["uncertainty_threshold"])
        self.kag_dl_model = keras.models.load_model(kag_dl_info["artifact_path"], compile=False)

    def _predict_beats_internal(
        self,
        beats: np.ndarray,
        rr_features: np.ndarray | None,
        model_choice: str,
        max_gradcam_beats: int = 300,
    ) -> tuple[str, float, float, list[dict], np.ndarray]:
        """Run calibrated prediction + Grad-CAM on segmented (N, 187) beats."""
        n = beats.shape[0]
        use_interpatient = (
            model_choice == "interpatient"
            or (model_choice == "auto" and rr_features is not None)
        )

        if use_interpatient and rr_features is not None:
            feats = extract_tabular_features(beats, rr_features)
            raw_probs = _pad_probs_to_5_classes(
                self.inter_model.predict_proba(feats), self.inter_model.classes_
            )
            temp = self.inter_temp
            thr = self.inter_thr
            used_model = f"interpatient:{self.inter_name} (+gradcam:{self.inter_dl_name})"
            cam_model = self.inter_dl_model
        elif model_choice == "interpatient":
            raw_probs = self.inter_dl_model.predict(
                beats[:, :, np.newaxis], batch_size=256, verbose=0
            )
            temp = self.inter_dl_temp
            thr = self.inter_dl_thr
            used_model = f"interpatient:{self.inter_dl_name}"
            cam_model = self.inter_dl_model
        else:
            raw_probs = self.kag_dl_model.predict(
                beats[:, :, np.newaxis], batch_size=256, verbose=0
            )
            temp = self.kag_dl_temp
            thr = self.kag_dl_thr
            used_model = f"kaggle:{self.kag_dl_name}"
            cam_model = self.kag_dl_model

        cal_probs = apply_temperature(raw_probs, temp)
        preds = predict_with_uncertainty(cal_probs, threshold=thr)

        # Compute 1D Grad-CAM for all beats up to max_gradcam_beats (prioritizing abnormal/uncertain)
        cam_indices = np.arange(n)
        if n > max_gradcam_beats:
            priority = [i for i, p in enumerate(preds) if p["predicted_class"] != "N"]
            normals = [i for i, p in enumerate(preds) if p["predicted_class"] == "N"]
            chosen = (priority + normals)[:max_gradcam_beats]
            cam_indices = np.sort(np.asarray(chosen, dtype=np.int64))

        target_cls_idx = np.asarray(
            [AAMI_CLASSES.index(preds[i]["top_class"]) for i in cam_indices], dtype=np.int32
        )
        heatmaps = compute_gradcam_batch(cam_model, beats[cam_indices], class_indices=target_cls_idx)
        heatmap_map = {int(idx): heatmaps[k] for k, idx in enumerate(cam_indices)}
        return used_model, temp, thr, preds, heatmap_map

    def analyze_continuous_signal(
        self,
        signal: np.ndarray,
        fs: float,
        *,
        lead: str = "MLII",
        model_choice: str = "auto",
        is_demo: bool = False,
        source_label: str = "ecg_upload",
    ) -> dict:
        """Run shared preprocessing + calibrated classification + Grad-CAM on continuous ECG."""
        seg = preprocess_ecg(signal, fs=fs)
        duration_s = round(float(seg.signal_125hz_clean.size / TARGET_FS), 2)

        if seg.beats.shape[0] == 0:
            return {
                "mode": "ecg",
                "source_label": source_label,
                "is_demo": is_demo,
                "lead": lead,
                "sampling_rate_hz": float(fs),
                "processed_fs_hz": TARGET_FS,
                "duration_seconds": duration_s,
                "beat_count": 0,
                "bpm": None,
                "overall_status": "Could not read",
                "status_tone": "amber",
                "abnormal_beat_count": 0,
                "abnormal_percentage": 0.0,
                "uncertain_count": 0,
                "class_counts": {c: 0 for c in AAMI_CLASSES} | {"Uncertain": 0},
                "model_used": None,
                "waveform_preview_125hz": [
                    round(float(v), 5) for v in seg.signal_125hz_clean[: min(2500, seg.signal_125hz_clean.size)]
                ],
                "beats": [],
                "class_explanations": CLASS_EXPLANATIONS,
                "limitation_note": SCOPE_LIMITATION_NOTE,
            }

        used_model, temp, thr, preds, heatmap_map = self._predict_beats_internal(
            seg.beats, seg.rr_features, model_choice=model_choice
        )

        # Compute BPM from valid R-R intervals
        if seg.r_peaks.size >= 2:
            rr_sec = np.diff(seg.r_peaks) / float(TARGET_FS)
            valid_rr = rr_sec[(rr_sec >= 0.25) & (rr_sec <= 2.5)]
            med_rr = float(np.median(valid_rr)) if valid_rr.size > 0 else float(np.median(rr_sec))
            bpm = round(60.0 / max(1e-3, med_rr), 1)
        else:
            bpm = None

        counts = {c: 0 for c in AAMI_CLASSES}
        counts["Uncertain"] = 0
        beat_items: list[dict] = []

        for i in range(seg.beats.shape[0]):
            pr = preds[i]
            lbl = pr["predicted_class"]
            counts[lbl] = counts.get(lbl, 0) + 1
            hm = heatmap_map.get(i)
            beat_items.append(
                {
                    "index": i,
                    "r_peak_sample_125hz": int(seg.r_peaks[i]),
                    "time_s": round(float(seg.r_peaks[i] / TARGET_FS), 3),
                    "predicted_class": lbl,
                    "top_class": pr["top_class"],
                    "confidence": round(pr["confidence"], 4),
                    "is_uncertain": pr["is_uncertain"],
                    "probabilities": {k: round(v, 4) for k, v in pr["probabilities"].items()},
                    "waveform": [round(float(v), 5) for v in seg.beats[i]],
                    "gradcam": [round(float(v), 4) for v in hm] if hm is not None else None,
                    "explanation": CLASS_EXPLANATIONS.get(
                        pr["top_class"], CLASS_EXPLANATIONS["Q"]
                    )["plain_language"],
                }
            )

        abnormal_cnt = counts["S"] + counts["V"] + counts["F"] + counts["Q"]
        uncertain_cnt = counts["Uncertain"]
        n_beats = seg.beats.shape[0]
        abnormal_pct = round(100.0 * abnormal_cnt / max(1, n_beats), 2)

        if abnormal_cnt > 0:
            overall_status = "Abnormal beats detected"
            tone = "red"
        elif uncertain_cnt > max(1, int(0.3 * n_beats)):
            overall_status = "Uncertain beats present"
            tone = "amber"
        else:
            overall_status = "Regular (Normal beats only)"
            tone = "teal"

        preview_len = min(2500, seg.signal_125hz_clean.size)
        return {
            "mode": "ecg",
            "source_label": source_label,
            "is_demo": is_demo,
            "lead": lead,
            "sampling_rate_hz": float(fs),
            "processed_fs_hz": TARGET_FS,
            "duration_seconds": duration_s,
            "beat_count": n_beats,
            "bpm": bpm,
            "overall_status": overall_status,
            "status_tone": tone,
            "abnormal_beat_count": abnormal_cnt,
            "abnormal_percentage": abnormal_pct,
            "uncertain_count": uncertain_cnt,
            "class_counts": counts,
            "model_used": used_model,
            "temperature": temp,
            "uncertainty_threshold": thr,
            "waveform_preview_125hz": [
                round(float(v), 5) for v in seg.signal_125hz_clean[:preview_len]
            ],
            "beats": beat_items,
            "class_explanations": CLASS_EXPLANATIONS,
            "limitation_note": SCOPE_LIMITATION_NOTE,
        }

    def analyze_presegmented_beats(
        self,
        beats: list[list[float]] | np.ndarray,
        *,
        is_demo: bool = True,
        source_label: str = "sample_library",
        model_choice: str = "auto",
    ) -> dict:
        """Analyze pre-segmented 187-sample beats (Sample Library demo)."""
        arr = validate_presegmented_beats(np.asarray(beats, dtype=np.float32))
        choice = "kaggle_dl" if model_choice == "auto" else model_choice
        used_model, temp, thr, preds, heatmap_map = self._predict_beats_internal(
            arr, rr_features=None, model_choice=choice
        )

        counts = {c: 0 for c in AAMI_CLASSES}
        counts["Uncertain"] = 0
        beat_items: list[dict] = []
        for i in range(arr.shape[0]):
            pr = preds[i]
            lbl = pr["predicted_class"]
            counts[lbl] = counts.get(lbl, 0) + 1
            hm = heatmap_map.get(i)
            beat_items.append(
                {
                    "index": i,
                    "r_peak_sample_125hz": i * BEAT_LENGTH,
                    "time_s": round(i * (BEAT_LENGTH / TARGET_FS), 3),
                    "predicted_class": lbl,
                    "top_class": pr["top_class"],
                    "confidence": round(pr["confidence"], 4),
                    "is_uncertain": pr["is_uncertain"],
                    "probabilities": {k: round(v, 4) for k, v in pr["probabilities"].items()},
                    "waveform": [round(float(v), 5) for v in arr[i]],
                    "gradcam": [round(float(v), 4) for v in hm] if hm is not None else None,
                    "explanation": CLASS_EXPLANATIONS.get(
                        pr["top_class"], CLASS_EXPLANATIONS["Q"]
                    )["plain_language"],
                }
            )

        abnormal_cnt = counts["S"] + counts["V"] + counts["F"] + counts["Q"]
        uncertain_cnt = counts["Uncertain"]
        n_beats = arr.shape[0]
        abnormal_pct = round(100.0 * abnormal_cnt / max(1, n_beats), 2)

        if abnormal_cnt > 0:
            overall_status = "Abnormal beats detected"
            tone = "red"
        elif uncertain_cnt > 0:
            overall_status = "Uncertain beats present"
            tone = "amber"
        else:
            overall_status = "Regular (Normal beats only)"
            tone = "teal"

        return {
            "mode": "ecg",
            "source_label": source_label,
            "is_demo": is_demo,
            "lead": "MLII (Demo Beat)",
            "sampling_rate_hz": float(TARGET_FS),
            "processed_fs_hz": TARGET_FS,
            "duration_seconds": round(n_beats * BEAT_LENGTH / TARGET_FS, 2),
            "beat_count": n_beats,
            "bpm": None,
            "overall_status": overall_status,
            "status_tone": tone,
            "abnormal_beat_count": abnormal_cnt,
            "abnormal_percentage": abnormal_pct,
            "uncertain_count": uncertain_cnt,
            "class_counts": counts,
            "model_used": used_model,
            "temperature": temp,
            "uncertainty_threshold": thr,
            "waveform_preview_125hz": [round(float(v), 5) for v in arr[0]],
            "beats": beat_items,
            "class_explanations": CLASS_EXPLANATIONS,
            "limitation_note": SCOPE_LIMITATION_NOTE,
        }


@lru_cache(maxsize=1)
def get_inference_service() -> InferenceService:
    """Return cached InferenceService instance."""
    return InferenceService()


def load_sample_library() -> dict:
    path = MODELS_DIR / "sample_library.json"
    if not path.exists():
        return {"samples": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_comparison() -> dict:
    path = REPORTS_DIR / "phase2_evaluation.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
