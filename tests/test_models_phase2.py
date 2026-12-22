"""Unit tests for Phase 2 models, features, calibration, and Grad-CAM."""

from __future__ import annotations

import numpy as np

from ml.calibration import apply_temperature, fit_temperature, predict_with_uncertainty
from ml.constants import AAMI_CLASSES, BEAT_LENGTH
from ml.dl_models import (
    CategoricalFocalLoss,
    build_cnn_bilstm_attention,
    build_notebook_cnn,
    build_resnet1d,
)
from ml.explainability import compute_gradcam_1d
from ml.features import extract_tabular_features
from ml.imbalance import oversample_and_augment_training_split


def test_feature_extractor_with_and_without_rr() -> None:
    beats = np.random.default_rng(0).uniform(0, 1, size=(6, BEAT_LENGTH)).astype(np.float32)
    f_no_rr = extract_tabular_features(beats, rr_features=None)
    rr = np.full((6, 4), 0.8, dtype=np.float32)
    f_with_rr = extract_tabular_features(beats, rr_features=rr)

    assert f_no_rr.shape[0] == 6
    assert f_with_rr.shape[0] == 6
    assert f_with_rr.shape[1] > f_no_rr.shape[1]
    assert np.all(np.isfinite(f_with_rr))


def test_dl_models_and_gradcam_shapes() -> None:
    beat = np.random.default_rng(1).uniform(0, 1, size=(BEAT_LENGTH,)).astype(np.float32)
    for builder in (build_notebook_cnn, build_resnet1d, build_cnn_bilstm_attention):
        m = builder()
        p = m.predict(beat[np.newaxis, :, np.newaxis], verbose=0)
        assert p.shape == (1, len(AAMI_CLASSES))
        assert np.isclose(p.sum(), 1.0, atol=1e-4)

        cam, cls_idx = compute_gradcam_1d(m, beat)
        assert cam.shape == (BEAT_LENGTH,)
        assert 0 <= cls_idx < len(AAMI_CLASSES)
        assert float(cam.min()) >= 0.0 and float(cam.max()) <= 1.0


def test_calibration_and_uncertainty_threshold() -> None:
    rng = np.random.default_rng(2)
    val_probs = rng.dirichlet(np.ones(5), size=100).astype(np.float32)
    y_val = np.argmax(val_probs, axis=1)
    t = fit_temperature(val_probs, y_val)
    assert 0.1 <= t <= 10.0

    cal = apply_temperature(val_probs, t)
    assert np.allclose(cal.sum(axis=1), 1.0, atol=1e-4)

    uncertain = predict_with_uncertainty(np.array([[0.25, 0.25, 0.2, 0.15, 0.15]], dtype=np.float32), threshold=0.60)
    assert uncertain[0]["predicted_class"] == "Uncertain"
    assert uncertain[0]["is_uncertain"] is True


def test_oversample_and_focal_loss(tmp_path) -> None:
    X = np.random.default_rng(3).uniform(0, 1, size=(25, BEAT_LENGTH)).astype(np.float32)
    y = np.array([0] * 18 + [1] * 4 + [2] * 3, dtype=np.int64)
    Xb, yb = oversample_and_augment_training_split(X, y, target_per_class=10, seed=3)
    assert Xb.shape == (30, BEAT_LENGTH)
    vals, cnts = np.unique(yb, return_counts=True)
    assert list(vals) == [0, 1, 2]
    assert np.all(cnts == 10)

    loss_fn = CategoricalFocalLoss(gamma=2.0, alpha=[1.0, 2.0, 2.0, 2.0, 2.0])
    loss_val = loss_fn(np.array([0, 1]), np.array([[0.8, 0.05, 0.05, 0.05, 0.05], [0.1, 0.7, 0.1, 0.05, 0.05]], dtype=np.float32))
    assert loss_val.shape == ()
    assert float(loss_val) > 0.0

    # Verify Keras save/reload roundtrip for custom AttentionPooling1D and CategoricalFocalLoss
    import keras

    m = build_cnn_bilstm_attention()
    m.compile(optimizer="adam", loss=loss_fn)
    ckpt = tmp_path / "roundtrip.keras"
    m.save(ckpt)
    reloaded = keras.models.load_model(ckpt)
    p1 = m.predict(X[:2, :, np.newaxis], verbose=0)
    p2 = reloaded.predict(X[:2, :, np.newaxis], verbose=0)
    np.testing.assert_allclose(p1, p2, atol=1e-5)
