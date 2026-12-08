"""CNN image-classification demo based on the cnn_demo notebook imports.

Run::

    python cnn_demo.py

TensorFlow runs a convolutional network on CIFAR-10. Without TensorFlow, the
script runs an offline MLP baseline on scikit-learn's bundled 8x8 digits data;
the selected dataset and backend are printed. This notebook contained imports
only, so a complete training workflow is supplied here.

Dependencies: NumPy and scikit-learn. TensorFlow is required for the CNN/CIFAR-10.
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

try:
    import tensorflow as tf
except ImportError:
    tf = None


class CifarCNNClassifier:
    """Train a CNN on CIFAR-10 or an MLP fallback on bundled digit data."""

    def __init__(self, epochs: int = 10, batch_size: int = 64, random_state: int = 42) -> None:
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.backend = "TensorFlow CNN" if tf is not None else "scikit-learn MLP fallback"
        self.model = None

    @staticmethod
    def load_data(use_cifar10: bool):
        if use_cifar10:
            if tf is None:
                raise RuntimeError("CIFAR-10 requires TensorFlow; use --dataset digits for offline mode")
            (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
            return x_train, y_train.ravel(), x_test, y_test.ravel(), "CIFAR-10 (32x32 RGB)"
        data = load_digits()
        x_train, x_test, y_train, y_test = train_test_split(
            data.data.astype(np.float32) / 16.0,
            data.target,
            test_size=0.2,
            random_state=42,
            stratify=data.target,
        )
        return x_train, y_train, x_test, y_test, "scikit-learn handwritten digits (8x8 fallback)"

    def _build_model(self):
        regularizer = tf.keras.regularizers.l2(1e-4)
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(32, 32, 3)),
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomTranslation(0.1, 0.1),
                tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=regularizer),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=regularizer),
                tf.keras.layers.MaxPooling2D(),
                tf.keras.layers.Dropout(0.2),
                tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu", kernel_regularizer=regularizer),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu", kernel_regularizer=regularizer),
                tf.keras.layers.MaxPooling2D(),
                tf.keras.layers.Dropout(0.3),
                tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu", kernel_regularizer=regularizer),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.MaxPooling2D(),
                tf.keras.layers.Dropout(0.4),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(128, activation="relu"),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.Dense(10, activation="softmax"),
            ]
        )
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, is_image_data: bool) -> "CifarCNNClassifier":
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if len(x_train) != len(y) or len(y) < 10 or not set(np.unique(y)).issubset(set(range(10))):
            raise ValueError("training images and labels must align and use class labels 0 through 9")
        if tf is not None and is_image_data:
            x = np.asarray(x_train, dtype=np.float32) / 255.0
            if x.ndim != 4 or x.shape[1:] != (32, 32, 3):
                raise ValueError("CIFAR CNN expects input shape (n, 32, 32, 3)")
            tf.keras.utils.set_random_seed(self.random_state)
            self.model = self._build_model()
            schedule = tf.keras.callbacks.LearningRateScheduler(
                lambda epoch, rate: rate if epoch < 5 else rate * 0.95
            )
            self.history = self.model.fit(
                x,
                y,
                batch_size=self.batch_size,
                epochs=self.epochs,
                validation_split=0.1,
                callbacks=[schedule],
                verbose=0,
            )
            self.input_size = None
        else:
            x = np.asarray(x_train, dtype=np.float32)
            if x.ndim > 2:
                x = x.reshape(len(x), -1)
            self.input_size = x.shape[1]
            self.model = MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                batch_size=min(self.batch_size, len(x)),
                max_iter=max(self.epochs, 100),
                early_stopping=True,
                random_state=self.random_state,
            )
            self.model.fit(x, y)
        return self

    def predict(self, images: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("call fit() before predict()")
        x = np.asarray(images, dtype=np.float32)
        if self.input_size is None:
            if x.ndim == 3:
                x = x[np.newaxis, ...]
            if x.ndim != 4 or x.shape[1:] != (32, 32, 3):
                raise ValueError("CNN input must be shaped (n, 32, 32, 3)")
            return self.model.predict(x / 255.0, verbose=0).argmax(axis=1)
        if x.ndim > 2:
            x = x.reshape(len(x), -1)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != self.input_size:
            raise ValueError(f"fallback input must flatten to {self.input_size} pixels")
        return self.model.predict(x)

    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> dict[str, object]:
        labels = np.asarray(y_test, dtype=np.int64).reshape(-1)
        predictions = self.predict(x_test)
        return {
            "accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(labels, predictions, labels=np.arange(10)),
            "report": classification_report(labels, predictions, labels=np.arange(10), zero_division=0),
            "predictions": predictions,
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("auto", "cifar10", "digits"), default="auto")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--examples", type=int, default=10)
    args = parser.parse_args(argv)
    use_cifar = args.dataset == "cifar10" or (args.dataset == "auto" and tf is not None)
    x_train, y_train, x_test, y_test, name = CifarCNNClassifier.load_data(use_cifar)
    model = CifarCNNClassifier(epochs=args.epochs, batch_size=args.batch_size)
    model.fit(x_train, y_train, is_image_data=use_cifar)
    result = model.evaluate(x_test, y_test)
    print(f"Dataset: {name}")
    print(f"Training samples: {len(y_train)} | Test samples: {len(y_test)}")
    print(f"Backend: {model.backend} | Test accuracy: {result['accuracy']:.4f} | Macro F1: {result['macro_f1']:.4f}")
    print("Confusion matrix:")
    print(result["confusion_matrix"])
    print("Classification report:")
    print(result["report"])
    print("Sample predictions (true -> predicted):")
    for actual, predicted in zip(y_test[:args.examples], result["predictions"][:args.examples]):
        print(f"  {int(actual)} -> {int(predicted)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
