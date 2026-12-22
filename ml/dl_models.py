"""Deep learning models (TensorFlow/Keras): Notebook CNN, 1D ResNet, CNN+BiLSTM+Attention."""

from __future__ import annotations

import keras
from keras import layers
import tensorflow as tf

from ml.constants import AAMI_CLASSES, BEAT_LENGTH


@keras.saving.register_keras_serializable(package="pulsesense")
class AttentionPooling1D(layers.Layer):
    """Additive (Bahdanau-style) temporal attention pooling over sequence steps."""

    def __init__(self, hidden_dim: int = 64, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim

    def build(self, input_shape):
        feat_dim = int(input_shape[-1])
        self.W = self.add_weight(
            name="attn_W",
            shape=(feat_dim, self.hidden_dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="attn_b",
            shape=(self.hidden_dim,),
            initializer="zeros",
            trainable=True,
        )
        self.v = self.add_weight(
            name="attn_v",
            shape=(self.hidden_dim, 1),
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, inputs):
        # inputs: (B, T, D)
        score = keras.ops.tanh(keras.ops.matmul(inputs, self.W) + self.b)
        logits = keras.ops.matmul(score, self.v)  # (B, T, 1)
        weights = keras.ops.softmax(logits, axis=1)
        return keras.ops.sum(inputs * weights, axis=1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"hidden_dim": self.hidden_dim})
        return cfg


@keras.saving.register_keras_serializable(package="pulsesense")
class CategoricalFocalLoss(keras.losses.Loss):
    """Sparse-integer-compatible multi-class focal loss for imbalanced ECG beats."""

    def __init__(self, gamma: float = 2.0, alpha: list[float] | None = None, **kwargs):
        super().__init__(**kwargs)
        self.gamma = float(gamma)
        self.alpha = list(alpha) if alpha is not None else None

    def call(self, y_true, y_pred):
        y_true_int = keras.ops.cast(keras.ops.reshape(y_true, [-1]), "int32")
        y_pred_clipped = keras.ops.clip(y_pred, 1e-7, 1.0 - 1e-7)
        num_classes = keras.ops.shape(y_pred_clipped)[-1]
        y_oh = keras.ops.one_hot(y_true_int, num_classes=num_classes)

        p_t = keras.ops.sum(y_oh * y_pred_clipped, axis=-1)
        focal_factor = keras.ops.power(1.0 - p_t, self.gamma)
        ce = -keras.ops.log(p_t)

        if self.alpha is not None:
            alpha_vec = keras.ops.convert_to_tensor(self.alpha, dtype="float32")
            alpha_t = keras.ops.take(alpha_vec, y_true_int, axis=0)
            return alpha_t * focal_factor * ce
        return focal_factor * ce

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"gamma": self.gamma, "alpha": self.alpha})
        return cfg


def build_notebook_cnn(
    input_length: int = BEAT_LENGTH,
    num_classes: int = len(AAMI_CLASSES),
) -> keras.Model:
    """Notebook baseline CNN (corrected to use all 187 samples)."""
    inp = keras.Input(shape=(input_length, 1), name="ecg_beat")
    x = layers.Conv1D(64, 6, activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(pool_size=3, strides=2, padding="same")(x)

    x = layers.Conv1D(64, 3, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(pool_size=2, strides=2, padding="same")(x)

    x = layers.Conv1D(64, 3, activation="relu", name="gradcam_target_conv")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(pool_size=2, strides=2, padding="same")(x)

    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inp, out, name="notebook_cnn")


def _residual_block_1d(x, filters: int, stride: int = 1, dropout: float = 0.15, name: str | None = None):
    """Pre-activation-style 1D residual block with optional stride downsampling."""
    shortcut = x
    y = layers.Conv1D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.ReLU()(y)
    y = layers.Dropout(dropout)(y)
    y = layers.Conv1D(filters, 3, strides=1, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)

    if stride != 1 or int(x.shape[-1]) != filters:
        shortcut = layers.Conv1D(filters, 1, strides=stride, padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    out = layers.Add()([y, shortcut])
    return layers.ReLU(name=name)(out)


def build_resnet1d(
    input_length: int = BEAT_LENGTH,
    num_classes: int = len(AAMI_CLASSES),
) -> keras.Model:
    """Compact 1D ResNet for ECG beat classification."""
    inp = keras.Input(shape=(input_length, 1), name="ecg_beat")
    x = layers.Conv1D(32, 7, strides=2, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = _residual_block_1d(x, 32, stride=1, dropout=0.10)
    x = _residual_block_1d(x, 48, stride=2, dropout=0.15)
    x = _residual_block_1d(x, 64, stride=2, dropout=0.15)
    x = _residual_block_1d(x, 96, stride=2, dropout=0.20, name="gradcam_target_conv")

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    out = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inp, out, name="resnet1d")


def build_cnn_bilstm_attention(
    input_length: int = BEAT_LENGTH,
    num_classes: int = len(AAMI_CLASSES),
) -> keras.Model:
    """Hybrid Conv1D + Bidirectional LSTM + Attention pooling architecture."""
    inp = keras.Input(shape=(input_length, 1), name="ecg_beat")
    x = layers.Conv1D(32, 5, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool1D(pool_size=2, strides=2, padding="same")(x)

    x = layers.Conv1D(64, 5, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool1D(pool_size=2, strides=2, padding="same")(x)

    x = layers.Conv1D(96, 3, padding="same", activation="relu", name="gradcam_target_conv")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(pool_size=2, strides=2, padding="same")(x)
    x = layers.Dropout(0.20)(x)

    x = layers.Bidirectional(layers.LSTM(32, return_sequences=True, dropout=0.15))(x)
    x = AttentionPooling1D(hidden_dim=48, name="temporal_attention")(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    out = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inp, out, name="cnn_bilstm_attention")
