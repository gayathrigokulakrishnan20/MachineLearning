"""Sequential dense neural network for handwritten digit recognition.

When TensorFlow is installed, this uses MNIST and the notebook's Keras model:
784 inputs -> 512 ReLU -> Dropout(0.50) -> 256 ReLU -> Dropout(0.25) -> 10
softmax outputs. Without TensorFlow, it runs on scikit-learn's built-in 8x8
digits data using a clearly labeled MLP fallback.

Run::

    python Sequential_Model_Keras.py
    python Sequential_Model_Keras.py --dataset mnist
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


class SequentialDigitClassifier:
    """Load digits, fit a sequential dense model, and report classification metrics."""

    CLASS_NAMES = [str(number) for number in range(10)]

    def __init__(self, random_state: int = 42, dataset: str = "auto") -> None:
        if dataset not in {"auto", "mnist", "digits"}:
            raise ValueError("dataset must be 'auto', 'mnist', or 'digits'")
        self.random_state = random_state
        self.dataset_request = dataset
        self.dataset_name = ""
        self.backend = ""
        self.model = None

    @staticmethod
    def _tensorflow_available() -> bool:
        try:
            import tensorflow  # noqa: F401
            return True
        except ImportError:
            return False

    def load_data(self) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Return normalized flat training data and optional official MNIST test data."""
        has_tensorflow = self._tensorflow_available()
        use_mnist = self.dataset_request == "mnist" or (self.dataset_request == "auto" and has_tensorflow)
        if use_mnist:
            if not has_tensorflow:
                raise RuntimeError("TensorFlow is required to load MNIST; use --dataset digits instead")
            from tensorflow.keras.datasets import mnist
            (x_train, y_train), (x_test, y_test) = mnist.load_data()
            self.dataset_name = "MNIST (28x28)"
            return (
                x_train.reshape(len(x_train), -1).astype(np.float32) / 255.0,
                y_train.astype(np.int64),
                x_test.reshape(len(x_test), -1).astype(np.float32) / 255.0,
                y_test.astype(np.int64),
            )
        digits = load_digits()
        self.dataset_name = "scikit-learn digits (8x8 fallback)"
        return digits.data.astype(np.float32) / 16.0, digits.target.astype(np.int64), None, None

    def _build_keras_model(self):
        """Build the Keras Sequential architecture from the MNIST notebook."""
        from tensorflow import keras
        model = keras.Sequential([
            keras.Input(shape=(784,)),
            keras.layers.Dense(512, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dropout(0.25),
            keras.layers.Dense(10, activation="softmax"),
        ], name="sequential_mnist_classifier")
        model.compile(
            optimizer="rmsprop",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def fit(
        self,
        x_train: np.ndarray,
        y_train: Sequence[int],
        x_test: Optional[np.ndarray] = None,
        y_test: Optional[Sequence[int]] = None,
        epochs: int = 10,
        batch_size: int = 128,
    ) -> "SequentialDigitClassifier":
        """Train on the provided set and reserve official or stratified test data."""
        x = np.asarray(x_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if x.ndim != 2 or len(x) != len(y) or x.shape[1] not in {64, 784}:
            raise ValueError("x_train must be aligned flattened 8x8 or 28x28 digit images")
        if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("pixel values must be finite and normalized to [0, 1]")
        if set(np.unique(y)) != set(range(10)):
            raise ValueError("training labels must contain digits 0 through 9")
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")

        if x_test is None or y_test is None:
            x_train_split, x_test_split, y_train_split, y_test_split = train_test_split(
                x, y, test_size=0.20, random_state=self.random_state, stratify=y,
            )
        else:
            x_train_split, y_train_split = x, y
            x_test_split = np.asarray(x_test, dtype=np.float32)
            y_test_split = np.asarray(y_test, dtype=np.int64).reshape(-1)
            if x_test_split.ndim != 2 or x_test_split.shape[1] != x.shape[1] or len(x_test_split) != len(y_test_split):
                raise ValueError("x_test and y_test must align with the training feature width")
        self._y_test = y_test_split
        self._train_size = len(y_train_split)
        if x.shape[1] == 784 and self._tensorflow_available():
            import tensorflow as tf
            tf.keras.utils.set_random_seed(self.random_state)
            self.model = self._build_keras_model()
            self.backend = "TensorFlow/Keras Sequential"
            self.model.fit(
                x_train_split, y_train_split, batch_size=batch_size, epochs=epochs,
                validation_split=0.1, verbose=0,
            )
        else:
            self.model = MLPClassifier(
                hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
                batch_size=batch_size, max_iter=epochs, early_stopping=True,
                n_iter_no_change=8, random_state=self.random_state,
            )
            self.model.fit(x_train_split, y_train_split)
            self.backend = "scikit-learn MLP fallback (128, 64; no dropout)"
        self._x_test = x_test_split
        return self

    def evaluate(self) -> dict[str, object]:
        """Compute accuracy, macro metrics, confusion matrix, and class report."""
        if self.model is None or not hasattr(self, "_x_test"):
            raise RuntimeError("call fit() before evaluate()")
        if self.backend == "TensorFlow/Keras Sequential":
            probabilities = np.asarray(self.model.predict(self._x_test, verbose=0))
            predictions = probabilities.argmax(axis=1)
        else:
            predictions = self.model.predict(self._x_test)
            probabilities = self.model.predict_proba(self._x_test)
        return {
            "accuracy": accuracy_score(self._y_test, predictions),
            "macro_precision": precision_score(self._y_test, predictions, average="macro", zero_division=0),
            "macro_recall": recall_score(self._y_test, predictions, average="macro", zero_division=0),
            "macro_f1": f1_score(self._y_test, predictions, average="macro", zero_division=0),
            "weighted_f1": f1_score(self._y_test, predictions, average="weighted", zero_division=0),
            "confusion_matrix": confusion_matrix(self._y_test, predictions, labels=np.arange(10)),
            "classification_report": classification_report(
                self._y_test, predictions, labels=np.arange(10),
                target_names=self.CLASS_NAMES, zero_division=0,
            ),
            "predictions": predictions,
            "probabilities": probabilities,
        }

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return predicted digit labels and probabilities for flat image rows."""
        if self.model is None:
            raise RuntimeError("call fit() before predict()")
        x = np.asarray(images, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self._x_test.shape[1]:
            raise ValueError(f"images must contain {self._x_test.shape[1]} pixels per row")
        if self.backend == "TensorFlow/Keras Sequential":
            probabilities = np.asarray(self.model.predict(x, verbose=0))
            labels = probabilities.argmax(axis=1)
        else:
            labels = self.model.predict(x)
            probabilities = self.model.predict_proba(x)
        return labels, probabilities


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("auto", "mnist", "digits"), default="auto")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)

    classifier = SequentialDigitClassifier(dataset=args.dataset)
    x_train, y_train, x_test, y_test = classifier.load_data()
    classifier.fit(x_train, y_train, x_test, y_test, epochs=args.epochs, batch_size=args.batch_size)
    metrics = classifier.evaluate()
    print(f"Dataset: {classifier.dataset_name}")
    print(f"Train rows: {classifier._train_size:,} | Test rows: {len(classifier._y_test):,} | Input pixels: {x_train.shape[1]}")
    print(f"Backend: {classifier.backend}")
    if classifier.backend == "TensorFlow/Keras Sequential":
        print("Architecture: 784 -> 512 -> dropout(0.50) -> 256 -> dropout(0.25) -> 10 softmax")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro precision: {metrics['macro_precision']:.4f}")
    print(f"Macro recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print("Confusion matrix (true rows, predicted columns; labels 0-9):")
    print(metrics["confusion_matrix"])
    print("Classification report:")
    print(metrics["classification_report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
