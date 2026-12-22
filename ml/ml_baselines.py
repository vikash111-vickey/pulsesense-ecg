"""Classical ML baseline models: Random Forest, SVM, and XGBoost."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from ml.constants import AAMI_CLASSES


def _pad_probs_to_5_classes(probs: np.ndarray, classes_seen: np.ndarray) -> np.ndarray:
    """Ensure predicted probability array always has 5 columns [N, S, V, F, Q]."""
    n_classes = len(AAMI_CLASSES)
    if probs.shape[1] == n_classes and np.array_equal(classes_seen, np.arange(n_classes)):
        return probs.astype(np.float32)
    out = np.zeros((probs.shape[0], n_classes), dtype=np.float32)
    for col_idx, cls_id in enumerate(classes_seen):
        out[:, int(cls_id)] = probs[:, col_idx]
    return out


def train_and_predict_ml_baselines(
    X_feat_train: np.ndarray,
    y_train: np.ndarray,
    X_feat_val: np.ndarray,
    X_feat_test: np.ndarray,
    artifacts_dir: Path,
    split_tag: str,
    seed: int = 42,
) -> dict[str, dict]:
    """Train Random Forest, RBF SVM, and XGBoost baselines and return val/test probabilities."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    # 1. Random Forest
    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=24,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(X_feat_train, y_train)
    rf_path = artifacts_dir / f"{split_tag}_rf.joblib"
    joblib.dump(rf, rf_path, compress=3)
    results["random_forest"] = {
        "model": rf,
        "artifact_path": rf_path,
        "classes": rf.classes_,
        "val_probs": _pad_probs_to_5_classes(rf.predict_proba(X_feat_val), rf.classes_),
    }

    # 2. RBF SVM (cap training rows at 20,000 stratified when larger so O(N^2) kernel stays fast)
    if len(y_train) > 20000:
        from sklearn.model_selection import StratifiedShuffleSplit

        sss = StratifiedShuffleSplit(n_splits=1, train_size=20000, random_state=seed)
        sub_idx, _ = next(sss.split(X_feat_train, y_train))
        X_svm, y_svm = X_feat_train[sub_idx], y_train[sub_idx]
    else:
        X_svm, y_svm = X_feat_train, y_train

    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    kernel="rbf",
                    C=3.0,
                    gamma="scale",
                    class_weight="balanced",
                    probability=True,
                    cache_size=512,
                    random_state=seed,
                ),
            ),
        ]
    )
    svm.fit(X_svm, y_svm)
    svm_path = artifacts_dir / f"{split_tag}_svm.joblib"
    joblib.dump(svm, svm_path, compress=3)
    svm_classes = svm.named_steps["svc"].classes_
    results["svm_rbf"] = {
        "model": svm,
        "artifact_path": svm_path,
        "classes": svm_classes,
        "val_probs": _pad_probs_to_5_classes(svm.predict_proba(X_feat_val), svm_classes),
    }

    # 3. XGBoost
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=seed,
    )
    xgb.fit(X_feat_train, y_train, sample_weight=sample_weights)
    xgb_path = artifacts_dir / f"{split_tag}_xgb.joblib"
    joblib.dump(xgb, xgb_path, compress=3)
    results["xgboost"] = {
        "model": xgb,
        "artifact_path": xgb_path,
        "classes": xgb.classes_,
        "val_probs": _pad_probs_to_5_classes(xgb.predict_proba(X_feat_val), xgb.classes_),
    }

    return results
