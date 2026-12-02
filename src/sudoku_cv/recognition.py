"""CNN digit recognition.

The model is trained on MNIST (handwritten digits) and applied to printed
digits: a domain shift documented in the README.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

CONFIDENCE_THRESHOLD = 0.70


def build_model():
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential([
        layers.Input((28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(128, activation="relu"), layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def load_model(path: str):
    from tensorflow import keras

    return keras.models.load_model(path, safe_mode=True)


def predict_board(model, digit_crops: List[List[Optional[np.ndarray]]],
                  threshold: float = CONFIDENCE_THRESHOLD) -> Tuple[List[List[int]], List[List[float]]]:
    """Classify each non-empty crop. Predictions below `threshold` become 0 (unknown)."""
    board = [[0] * 9 for _ in range(9)]
    conf = [[0.0] * 9 for _ in range(9)]
    idx, batch = [], []
    for r in range(9):
        for c in range(9):
            if digit_crops[r][c] is not None:
                idx.append((r, c))
                batch.append(digit_crops[r][c].astype("float32")[..., None] / 255.0)
    if batch:
        probs = model.predict(np.stack(batch), verbose=0)
        for (r, c), p in zip(idx, probs):
            conf[r][c] = float(p.max())
            board[r][c] = int(p.argmax()) if p.max() >= threshold else 0
    return board, conf
