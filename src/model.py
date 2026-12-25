"""Compact two-head CNN for Gole glyph recognition.

Each Gole glyph = main symbol (tens digit) + modifier (units digit), so the
network predicts main (10-way) and modifier (10-way); the pair class is
derived as 10*main + modifier. Depthwise-separable convolutions + global
average pooling keep the model small enough for int8 TinyML deployment.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import IMG  # noqa: E402


def build_two_head(width=1.0, dropout=0.25):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    def c(n):
        return max(8, int(n * width))

    inp = keras.Input(shape=(IMG, IMG, 1), name="glyph")
    x = layers.Conv2D(c(24), 3, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool2D()(x)                       # 16x16
    x = layers.SeparableConv2D(c(48), 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool2D()(x)                       # 8x8
    x = layers.SeparableConv2D(c(96), 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.SeparableConv2D(c(96), 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    main = layers.Dense(10, activation="softmax", name="main")(x)
    modifier = layers.Dense(10, activation="softmax", name="modifier")(x)
    model = keras.Model(inp, [main, modifier], name="gole_two_head")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss={"main": "sparse_categorical_crossentropy",
              "modifier": "sparse_categorical_crossentropy"},
        metrics={"main": "accuracy", "modifier": "accuracy"},
    )
    return model


def build_100way(width=1.0, dropout=0.25):
    """Comparison baseline: single 100-way head, same trunk."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    def c(n):
        return max(8, int(n * width))

    inp = keras.Input(shape=(IMG, IMG, 1), name="glyph")
    x = layers.Conv2D(c(24), 3, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.MaxPool2D()(x)
    x = layers.SeparableConv2D(c(48), 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.MaxPool2D()(x)
    x = layers.SeparableConv2D(c(96), 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(100, activation="softmax", name="pair")(x)
    model = keras.Model(inp, out, name="gole_100way")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
