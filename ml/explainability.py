"""1D Grad-CAM explainability over ECG beat waveforms."""

from __future__ import annotations

import keras
import numpy as np
import tensorflow as tf

from ml.constants import BEAT_LENGTH


def compute_gradcam_1d(
    model: keras.Model,
    beat: np.ndarray,
    class_index: int | None = None,
    layer_name: str = "gradcam_target_conv",
) -> tuple[np.ndarray, int]:
    """Compute normalized 187-point Grad-CAM heatmap for one ECG beat.

    Returns:
        (heatmap_187, explained_class_index) where heatmap_187 has values in [0, 1].
    """
    arr = np.asarray(beat, dtype=np.float32).reshape(1, BEAT_LENGTH, 1)
    target_layer = model.get_layer(layer_name)
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(tf.constant(arr), training=False)
        if class_index is None:
            class_index = int(tf.argmax(preds[0]).numpy())
        loss = preds[:, class_index]

    grads = tape.gradient(loss, conv_out)
    if grads is None:
        return np.zeros(BEAT_LENGTH, dtype=np.float32), class_index

    weights = tf.reduce_mean(grads, axis=1, keepdims=True)  # (1, 1, C)
    cam = tf.reduce_sum(weights * conv_out, axis=-1)[0]    # (T_conv,)
    cam = tf.nn.relu(cam).numpy().astype(np.float32)

    if cam.size == 0 or float(np.max(cam)) <= 1e-12:
        return np.zeros(BEAT_LENGTH, dtype=np.float32), class_index

    cam = cam / float(np.max(cam))
    x_old = np.linspace(0.0, 1.0, cam.size)
    x_new = np.linspace(0.0, 1.0, BEAT_LENGTH)
    heatmap = np.interp(x_new, x_old, cam).astype(np.float32)
    return np.clip(heatmap, 0.0, 1.0), class_index


def compute_gradcam_batch(
    model: keras.Model,
    beats: np.ndarray,
    class_indices: np.ndarray | None = None,
    layer_name: str = "gradcam_target_conv",
) -> np.ndarray:
    """Compute normalized 187-point Grad-CAM heatmaps for a batch of beats."""
    arr = np.asarray(beats, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    n = arr.shape[0]
    if n == 0:
        return np.empty((0, BEAT_LENGTH), dtype=np.float32)

    target_layer = model.get_layer(layer_name)
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(tf.constant(arr), training=False)
        if class_indices is None:
            idx = tf.argmax(preds, axis=1, output_type=tf.int32)
        else:
            idx = tf.constant(np.asarray(class_indices, dtype=np.int32))
        gather_idx = tf.stack([tf.range(n, dtype=tf.int32), idx], axis=1)
        scores = tf.gather_nd(preds, gather_idx)

    grads = tape.gradient(scores, conv_out)
    if grads is None:
        return np.zeros((n, BEAT_LENGTH), dtype=np.float32)

    weights = tf.reduce_mean(grads, axis=1, keepdims=True)  # (B, 1, C)
    cams = tf.nn.relu(tf.reduce_sum(weights * conv_out, axis=-1)).numpy().astype(np.float32)

    heatmaps = np.zeros((n, BEAT_LENGTH), dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, cams.shape[1])
    x_new = np.linspace(0.0, 1.0, BEAT_LENGTH)
    for i in range(n):
        cmax = float(np.max(cams[i]))
        if cmax > 1e-12:
            heatmaps[i] = np.clip(np.interp(x_new, x_old, cams[i] / cmax), 0.0, 1.0)
    return heatmaps
