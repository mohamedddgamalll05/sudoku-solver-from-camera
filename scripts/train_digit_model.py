"""Train the MNIST digit CNN (5 epochs, light augmentation) and save it as .keras.

Usage: python scripts/train_digit_model.py [--epochs 5] [--out models/digit_cnn.keras]
MNIST is downloaded by Keras on first use (~11 MB) and cached in ~/.keras/datasets.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sudoku_cv.recognition import build_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--out", default="models/digit_cnn.keras")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import tensorflow as tf
    from tensorflow.keras.datasets import mnist
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    tf.keras.utils.set_random_seed(args.seed)
    (x_tr, y_tr), (x_te, y_te) = mnist.load_data()
    x_tr = (x_tr / 255.0).astype("float32")[..., None]
    x_te = (x_te / 255.0).astype("float32")[..., None]

    gen = ImageDataGenerator(rotation_range=10, zoom_range=0.1, width_shift_range=0.1, height_shift_range=0.1)
    model = build_model()
    t0 = time.time()
    hist = model.fit(gen.flow(x_tr, y_tr, batch_size=64, seed=args.seed), epochs=args.epochs, verbose=2)
    loss, acc = model.evaluate(x_te, y_te, verbose=0)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out)
    metrics = {"mnist_test_accuracy": round(float(acc), 4), "mnist_test_loss": round(float(loss), 4),
               "epochs": args.epochs, "train_seconds": round(time.time() - t0, 1),
               "final_train_accuracy": round(float(hist.history["accuracy"][-1]), 4),
               "tensorflow": tf.__version__,
               "note": "MNIST test set is held out from training; it measures handwritten-digit accuracy only."}
    os.makedirs("results", exist_ok=True)
    with open("results/digit_model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    np.set_printoptions(linewidth=120)
    main()
