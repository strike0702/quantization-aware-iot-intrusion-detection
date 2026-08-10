"""ACNN-LSTM model builders for FP32 and Quantization-Aware Training."""

from __future__ import annotations

import tensorflow as tf
import tensorflow_model_optimization as tfmot
from tensorflow import keras
from tensorflow.keras import backend as K
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv1D,
    Conv2D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    Lambda,
    LSTM,
    MaxPooling1D,
    MaxPooling2D,
    Multiply,
    Reshape,
    Softmax,
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2

from iot_ids.config import ModelConfig


def build_acnn_lstm(input_shape: tuple[int, int], cfg: ModelConfig | None = None) -> Model:
    """
    Build the FP32 Attention-enhanced CNN-LSTM model.

    Architecture (Conv1D variant):
      Input -> Conv1D(64) -> MaxPool -> Dropout
            -> Conv1D(128) -> MaxPool -> Dropout
            -> LSTM(64, return_sequences)
            -> Attention (Dense score + Softmax + weighted sum)
            -> BatchNorm -> Dense(32) -> Dropout -> Dense(1, sigmoid)
    """
    cfg = cfg or ModelConfig()
    l2_reg = l2(cfg.l2_reg)

    inp = Input(shape=input_shape)

    x = Conv1D(
        filters=cfg.conv_filters[0],
        kernel_size=cfg.conv_kernel_size,
        activation="relu",
        padding="same",
        kernel_regularizer=l2_reg,
    )(inp)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(cfg.dropout_cnn)(x)

    x = Conv1D(
        filters=cfg.conv_filters[1],
        kernel_size=cfg.conv_kernel_size,
        activation="relu",
        padding="same",
        kernel_regularizer=l2_reg,
    )(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(cfg.dropout_cnn)(x)

    x = LSTM(
        cfg.lstm_units,
        return_sequences=True,
        recurrent_regularizer=l2_reg,
    )(x)

    score = Dense(1)(x)
    attention_weights = Softmax(axis=1)(score)
    weighted_seq = Multiply()([x, attention_weights])
    context = Lambda(lambda t: K.sum(t, axis=1))(weighted_seq)

    x = BatchNormalization()(context)
    x = Dense(cfg.dense_units, activation="relu")(x)
    x = Dropout(cfg.dropout_dense)(x)
    out = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=inp, outputs=out, name="acnn_lstm_fp32")
    return model


def _compute_lstm_timesteps(seq_len: int) -> int:
    """Timesteps after two MaxPool(2) operations."""
    return max(1, seq_len // 4)


def build_qat_acnn_lstm(input_shape: tuple[int, int], cfg: ModelConfig | None = None) -> Model:
    """
    Build the QAT-compatible ACNN-LSTM model.

    Engineering note: TensorFlow Model Optimization does not provide a
    ``QuantizeConfig`` for ``Conv1D``, so convolutional blocks use ``Conv2D``
    with kernel ``(3, 1)`` instead.  The attention context vector uses
    ``GlobalAveragePooling1D`` rather than a ``Lambda`` sum, because custom
    Lambda layers are not quantizable.
    """
    cfg = cfg or ModelConfig()
    seq_len = input_shape[0]
    lstm_steps = _compute_lstm_timesteps(seq_len)

    inp = Input(shape=input_shape)

    x = Reshape((seq_len, 1, 1))(inp)

    x = Conv2D(cfg.conv_filters[0], (cfg.conv_kernel_size, 1), activation="relu", padding="same")(x)
    x = MaxPooling2D((2, 1))(x)

    x = Conv2D(cfg.conv_filters[1], (cfg.conv_kernel_size, 1), activation="relu", padding="same")(x)
    x = MaxPooling2D((2, 1))(x)

    x = Reshape((lstm_steps, cfg.conv_filters[1]))(x)

    lstm_out = LSTM(cfg.lstm_units, return_sequences=True)(x)

    score = Dense(1)(lstm_out)
    attention_weights = Softmax(axis=1)(score)
    context = Multiply()([lstm_out, attention_weights])
    features = GlobalAveragePooling1D()(context)

    out = Dense(1, activation="sigmoid")(features)

    base_model = Model(inputs=inp, outputs=out, name="acnn_lstm_qat_base")

    def apply_quantization(layer: keras.layers.Layer) -> keras.layers.Layer:
        if isinstance(layer, (Conv2D, Dense)):
            return tfmot.quantization.keras.quantize_annotate_layer(layer)
        return layer

    annotated = keras.models.clone_model(base_model, clone_function=apply_quantization)
    qat_model = tfmot.quantization.keras.quantize_apply(annotated)
    qat_model._name = "acnn_lstm_qat"
    return qat_model


def compile_model(model: Model, cfg: ModelConfig | None = None) -> Model:
    """Compile a model with Adam optimizer and binary cross-entropy loss."""
    cfg = cfg or ModelConfig()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
