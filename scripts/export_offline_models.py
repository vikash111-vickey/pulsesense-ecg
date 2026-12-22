"""Export PulseSense trained models, filter coefficients, and metadata for 100% offline inference.

Outputs under frontend/public/offline/:
  - metadata.json          (explanations, thresholds, SOS filter coeffs, db4 filters, tensor manifest)
  - dl_weights.bin         (Float32 binary pack for interpatient notebook_cnn & kaggle cnn_bilstm_attention)
  - rf_weights.bin         (Packed tree arrays for interpatient RandomForestClassifier)
  - sample_library.json    (copy of models/sample_library.json)
  - phase2_evaluation.json (copy of reports/phase2_evaluation.json)
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", str(ROOT / ".cache_keras"))

import joblib
import keras
import numpy as np
import pywt
from scipy.signal import butter

import ml.dl_models  # noqa: F401
from ml.constants import (
    AAMI_CLASSES,
    BEAT_LENGTH,
    CLASS_EXPLANATIONS,
    SCOPE_LIMITATION_NOTE,
    TARGET_FS,
)

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
OUT_DIR = ROOT / "frontend" / "public" / "offline"


def _bn_scale_offset(bn_layer: keras.layers.BatchNormalization) -> tuple[np.ndarray, np.ndarray]:
    gamma, beta, mean, var = bn_layer.get_weights()
    eps = float(getattr(bn_layer, "epsilon", 1e-3))
    scale = gamma.astype(np.float64) / np.sqrt(var.astype(np.float64) + eps)
    offset = beta.astype(np.float64) - mean.astype(np.float64) * scale
    return scale.astype(np.float32), offset.astype(np.float32)


def _fuse_conv_bn(
    conv_layer: keras.layers.Conv1D,
    bn_layer: keras.layers.BatchNormalization,
) -> tuple[np.ndarray, np.ndarray]:
    weights = conv_layer.get_weights()
    w = weights[0].astype(np.float64)  # (K, Cin, Cout)
    b = weights[1].astype(np.float64) if len(weights) > 1 else np.zeros(w.shape[-1], dtype=np.float64)
    scale, offset = _bn_scale_offset(bn_layer)
    w_fused = w * scale.astype(np.float64).reshape((1, 1, -1))
    b_fused = b * scale.astype(np.float64) + offset.astype(np.float64)
    return w_fused.astype(np.float32), b_fused.astype(np.float32)


class BinaryPacker:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.offset = 0
        self.specs: dict[str, dict] = {}

    def add(self, name: str, arr: np.ndarray) -> dict:
        c = np.ascontiguousarray(arr, dtype=np.float32)
        raw = c.tobytes()
        spec = {
            "offset": self.offset,
            "length": int(c.size),
            "shape": list(c.shape),
        }
        self.chunks.append(raw)
        self.offset += len(raw)
        self.specs[name] = spec
        return spec

    def to_bytes(self) -> bytes:
        return b"".join(self.chunks)


def export_cnn(model: keras.Model, prefix: str, packer: BinaryPacker) -> dict:
    """Export notebook_cnn keeping pre-BN gradcam_target_conv intact."""
    specs: dict[str, dict] = {}
    conv_indices = [0, 1, 2]
    convs = [l for l in model.layers if isinstance(l, keras.layers.Conv1D)]
    bns = [l for l in model.layers if isinstance(l, keras.layers.BatchNormalization)]
    denses = [l for l in model.layers if isinstance(l, keras.layers.Dense)]

    assert len(convs) == 3 and len(bns) == 3 and len(denses) == 3
    for idx in conv_indices:
        cw, cb = convs[idx].get_weights()
        bs, bo = _bn_scale_offset(bns[idx])
        specs[f"conv{idx}_w"] = packer.add(f"{prefix}.conv{idx}_w", cw)
        specs[f"conv{idx}_b"] = packer.add(f"{prefix}.conv{idx}_b", cb)
        specs[f"bn{idx}_scale"] = packer.add(f"{prefix}.bn{idx}_scale", bs)
        specs[f"bn{idx}_offset"] = packer.add(f"{prefix}.bn{idx}_offset", bo)

    for idx, d in enumerate(denses):
        dw, db = d.get_weights()
        specs[f"dense{idx}_w"] = packer.add(f"{prefix}.dense{idx}_w", dw)
        specs[f"dense{idx}_b"] = packer.add(f"{prefix}.dense{idx}_b", db)

    return specs


def export_kag(model: keras.Model, prefix: str, packer: BinaryPacker) -> dict:
    """Export cnn_bilstm_attention keeping gradcam_target_conv pre-BN exact."""
    specs: dict[str, dict] = {}
    convs = [l for l in model.layers if isinstance(l, keras.layers.Conv1D)]
    bns = [l for l in model.layers if isinstance(l, keras.layers.BatchNormalization)]
    bidirs = [l for l in model.layers if isinstance(l, keras.layers.Bidirectional)]
    attns = [l for l in model.layers if l.__class__.__name__ == "AttentionPooling1D"]
    denses = [l for l in model.layers if isinstance(l, keras.layers.Dense)]

    assert len(convs) == 3 and len(bns) == 3 and len(bidirs) == 1 and len(attns) == 1 and len(denses) == 2

    # First two Conv1D -> BN -> ReLU blocks are linear before ReLU, so exact BN fusion applies
    for idx in (0, 1):
        fw, fb = _fuse_conv_bn(convs[idx], bns[idx])
        specs[f"conv{idx}_w"] = packer.add(f"{prefix}.conv{idx}_w", fw)
        specs[f"conv{idx}_b"] = packer.add(f"{prefix}.conv{idx}_b", fb)

    # Third Conv1D is gradcam_target_conv with ReLU BEFORE BatchNormalization
    c2w, c2b = convs[2].get_weights()
    bs2, bo2 = _bn_scale_offset(bns[2])
    specs["conv2_w"] = packer.add(f"{prefix}.conv2_w", c2w)
    specs["conv2_b"] = packer.add(f"{prefix}.conv2_b", c2b)
    specs["bn2_scale"] = packer.add(f"{prefix}.bn2_scale", bs2)
    specs["bn2_offset"] = packer.add(f"{prefix}.bn2_offset", bo2)

    # Bidirectional LSTM weights: [fwd_kernel, fwd_rec, fwd_bias, bwd_kernel, bwd_rec, bwd_bias]
    bw = bidirs[0].get_weights()
    assert len(bw) == 6
    specs["lstm_fwd_w"] = packer.add(f"{prefix}.lstm_fwd_w", bw[0])
    specs["lstm_fwd_u"] = packer.add(f"{prefix}.lstm_fwd_u", bw[1])
    specs["lstm_fwd_b"] = packer.add(f"{prefix}.lstm_fwd_b", bw[2])
    specs["lstm_bwd_w"] = packer.add(f"{prefix}.lstm_bwd_w", bw[3])
    specs["lstm_bwd_u"] = packer.add(f"{prefix}.lstm_bwd_u", bw[4])
    specs["lstm_bwd_b"] = packer.add(f"{prefix}.lstm_bwd_b", bw[5])

    # AttentionPooling1D: W (64, 48), b (48,), v (48, 1)
    aw, ab, av = attns[0].get_weights()
    specs["attn_w"] = packer.add(f"{prefix}.attn_w", aw)
    specs["attn_b"] = packer.add(f"{prefix}.attn_b", ab)
    specs["attn_v"] = packer.add(f"{prefix}.attn_v", av)

    # Dense(64, relu) and Dense(5, softmax)
    for idx, d in enumerate(denses):
        dw, db = d.get_weights()
        specs[f"dense{idx}_w"] = packer.add(f"{prefix}.dense{idx}_w", dw)
        specs[f"dense{idx}_b"] = packer.add(f"{prefix}.dense{idx}_b", db)

    return specs


def export_rf(rf_path: Path, out_bin: Path) -> dict:
    """Pack sklearn RandomForestClassifier trees into a compact little-endian binary file.

    Binary layout per forest:
      Header magic/tree_offsets -> per node:
        children_left  int32[N_nodes]
        children_right int32[N_nodes]
        feature        int16[N_nodes]   (-2 for leaf)
        threshold      float32[N_nodes]
        leaf_probs     float32[N_leaves, 5]   (normalized class counts for leaf nodes;
                                               children_left[u] == -1 maps to leaf_idx stored
                                               in ~children_right[u] or separate leaf map)
    Wait: even cleaner, store leaf_idx = -1 for internal, >=0 for leaf in int32 leaf_index[N_nodes]!
    """
    rf = joblib.load(rf_path)
    classes = [int(c) for c in rf.classes_]
    n_trees = len(rf.estimators_)
    tree_roots: list[int] = []

    children_left_all: list[np.ndarray] = []
    children_right_all: list[np.ndarray] = []
    feature_all: list[np.ndarray] = []
    threshold_all: list[np.ndarray] = []
    leaf_probs_list: list[np.ndarray] = []

    node_offset = 0
    leaf_offset = 0
    leaf_index_all: list[np.ndarray] = []

    for est in rf.estimators_:
        tr = est.tree_
        cnt = int(tr.node_count)
        tree_roots.append(node_offset)

        cl = tr.children_left.astype(np.int32).copy()
        cr = tr.children_right.astype(np.int32).copy()
        is_leaf = cl == -1
        cl[~is_leaf] += node_offset
        cr[~is_leaf] += node_offset

        feat = tr.feature.astype(np.int16)
        thr = tr.threshold.astype(np.float32)

        li = np.full(cnt, -1, dtype=np.int32)
        leaf_indices_local = np.nonzero(is_leaf)[0]
        li[leaf_indices_local] = np.arange(leaf_offset, leaf_offset + leaf_indices_local.size, dtype=np.int32)
        leaf_offset += int(leaf_indices_local.size)

        # Normalized leaf probabilities mapped to 5 AAMI classes
        vals = tr.value[leaf_indices_local, 0, :].astype(np.float64)
        sums = np.maximum(vals.sum(axis=1, keepdims=True), 1e-12)
        probs_raw = vals / sums
        probs_5 = np.zeros((leaf_indices_local.size, 5), dtype=np.float32)
        for col_idx, cls_id in enumerate(classes):
            probs_5[:, cls_id] = probs_raw[:, col_idx].astype(np.float32)

        children_left_all.append(cl)
        children_right_all.append(cr)
        feature_all.append(feat)
        threshold_all.append(thr)
        leaf_index_all.append(li)
        leaf_probs_list.append(probs_5)
        node_offset += cnt

    cl_cat = np.concatenate(children_left_all)
    cr_cat = np.concatenate(children_right_all)
    feat_cat = np.concatenate(feature_all)
    thr_cat = np.concatenate(threshold_all)
    li_cat = np.concatenate(leaf_index_all)
    lp_cat = np.vstack(leaf_probs_list)
    roots_arr = np.asarray(tree_roots, dtype=np.int32)

    # Pad feat_cat byte length to multiple of 4 for clean Float32/Int32 TypedArray alignment
    with out_bin.open("wb") as f:
        header = struct.pack(
            "<III",
            int(n_trees),
            int(node_offset),
            int(leaf_offset),
        )
        f.write(header)
        f.write(roots_arr.tobytes())
        f.write(cl_cat.tobytes())
        f.write(cr_cat.tobytes())
        f.write(li_cat.tobytes())
        f.write(thr_cat.tobytes())
        f.write(lp_cat.tobytes())
        f.write(feat_cat.tobytes())

    return {
        "n_trees": int(n_trees),
        "n_nodes": int(node_offset),
        "n_leaves": int(leaf_offset),
        "classes": classes,
        "bytes": int(out_bin.stat().st_size),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    registry = json.loads((MODELS_DIR / "model_registry.json").read_text(encoding="utf-8"))
    inter_info = registry["best_interpatient_model_info"]
    inter_dl_info = registry["best_interpatient_dl_info"]
    kag_dl_info = registry["best_kaggle_dl_info"]

    packer = BinaryPacker()
    inter_cnn = keras.models.load_model(inter_dl_info["artifact_path"], compile=False)
    kag_dl = keras.models.load_model(kag_dl_info["artifact_path"], compile=False)

    inter_cnn_specs = export_cnn(inter_cnn, "inter_cnn", packer)
    kag_dl_specs = export_kag(kag_dl, "kag_dl", packer)

    dl_bin_path = OUT_DIR / "dl_weights.bin"
    dl_bin_path.write_bytes(packer.to_bytes())

    rf_bin_path = OUT_DIR / "rf_weights.bin"
    rf_info = export_rf(Path(inter_info["artifact_path"]), rf_bin_path)

    # Exact SciPy SOS filter coefficients for 125 Hz preprocessing & R-peak detector
    sos_lp_40 = butter(4, min(40.0, 0.45 * TARGET_FS), btype="lowpass", fs=float(TARGET_FS), output="sos")
    sos_bp_qrs = butter(
        2, [5.0, min(15.0, 0.45 * TARGET_FS)], btype="bandpass", fs=float(TARGET_FS), output="sos"
    )
    db4 = pywt.Wavelet("db4")

    # Copy static sample_library & phase2_evaluation
    shutil.copyfile(MODELS_DIR / "sample_library.json", OUT_DIR / "sample_library.json")
    shutil.copyfile(REPORTS_DIR / "phase2_evaluation.json", OUT_DIR / "phase2_evaluation.json")

    metadata = {
        "aami_classes": list(AAMI_CLASSES),
        "beat_length": BEAT_LENGTH,
        "target_fs": TARGET_FS,
        "class_explanations": CLASS_EXPLANATIONS,
        "scope_limitation_note": SCOPE_LIMITATION_NOTE,
        "models": {
            "interpatient_rf": {
                "name": registry["best_interpatient_model"],
                "dl_cam_name": registry["best_interpatient_dl_model"],
                "temperature": float(inter_info["temperature"]),
                "uncertainty_threshold": float(inter_info["uncertainty_threshold"]),
                **rf_info,
            },
            "interpatient_dl": {
                "name": registry["best_interpatient_dl_model"],
                "temperature": float(inter_dl_info["temperature"]),
                "uncertainty_threshold": float(inter_dl_info["uncertainty_threshold"]),
                "tensors": inter_cnn_specs,
            },
            "kaggle_dl": {
                "name": registry["best_kaggle_dl_model"],
                "temperature": float(kag_dl_info["temperature"]),
                "uncertainty_threshold": float(kag_dl_info["uncertainty_threshold"]),
                "tensors": kag_dl_specs,
            },
        },
        "dsp": {
            "sos_lp_40": [[float(x) for x in row] for row in sos_lp_40],
            "sos_bp_qrs": [[float(x) for x in row] for row in sos_bp_qrs],
            "db4_dec_lo": [float(x) for x in db4.dec_lo],
            "db4_dec_hi": [float(x) for x in db4.dec_hi],
        },
    }

    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Exported offline assets to:", OUT_DIR)
    print("  dl_weights.bin bytes:", dl_bin_path.stat().st_size)
    print("  rf_weights.bin bytes:", rf_bin_path.stat().st_size)
    print("  metadata.json bytes: ", (OUT_DIR / "metadata.json").stat().st_size)


if __name__ == "__main__":
    main()
