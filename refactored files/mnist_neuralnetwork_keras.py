"""Recognize handwritten digits with a 64-32-10 dense neural network.

Run from this directory::

    python Building_a_Neural_Network_for_Handwritten_Digit_Recognition_using_the_MNIST_dataset.py

When TensorFlow is installed, the script trains the notebook's Keras network
on MNIST (28x28 images). Without TensorFlow, it runs with scikit-learn's bundled
8x8 handwritten digits dataset so the example works offline. The output states
which dataset/backend it used. Install TensorFlow to train on full MNIST.

Dependencies: NumPy and scikit-learn. TensorFlow is optional.
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

try:
    import tensorflow as tf
except ImportError:
    tf = None


class HandwrittenDigitClassifier:
    """Train a dense neural network and evaluate ten-class digit predictions."""

    def __init__(self, random_state: int = 42, epochs: int = 10, batch_size: int = 32) -> None:
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        self.random_state = random_state
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.backend = "TensorFlow/Keras MNIST" if tf is not None else "scikit-learn MLP / bundled 8x8 digits"
        self.dataset_name = "MNIST" if tf is not None else "scikit-learn handwritten digits"

    @staticmethod
    def load_data(use_mnist: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load MNIST via Keras, or sklearn digits as the offline fallback."""
        if use_mnist:
            if tf is None:
                raise RuntimeError("MNIST via Keras requires TensorFlow; omit --dataset mnist to use offline digits")
            (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
            x_train = x_train.reshape(-1, 784).astype(np.float32) / 255.0
            x_test = x_test.reshape(-1, 784).astype(np.float32) / 255.0
            return x_train, y_train.astype(np.int64), x_test, y_test.astype(np.int64)

        digits = load_digits()
        x_train, x_test, y_train, y_test = train_test_split(
            digits.data.astype(np.float32) / 16.0,
            digits.target.astype(np.int64),
            test_size=0.2,
            random_state=42,
            stratify=digits.target,
        )
        return x_train, y_train, x_test, y_test

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "HandwrittenDigitClassifier":
        """Fit the 64-32 hidden layer network on flattened normalized images."""
        x = np.asarray(x_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if x.ndim != 2 or x.shape[0] != y.size or x.shape[0] < 10:
            raise ValueError("training features must be 2D and align with at least 10 labels")
        if not np.isfinite(x).all() or not set(np.unique(y)).issubset(set(range(10))):
            raise ValueError("features must be finite and labels must be digits 0 through 9")
        self.input_size = x.shape[1]

        if tf is not None:
            tf.keras.utils.set_random_seed(self.random_state)
            self.model = tf.keras.Sequential(
                [
                    tf.keras.layers.Input(shape=(self.input_size,)),
                    tf.keras.layers.Dense(64, activation="relu"),
                    tf.keras.layers.Dense(32, activation="relu"),
                    tf.keras.layers.Dense(10, activation="softmax"),
                ]
            )
            self.model.compile(
                optimizer="adam",
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            self.history = self.model.fit(
                x,
                y,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=0.1,
                verbose=0,
            )
        else:
            self.model = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                batch_size=min(self.batch_size, len(x)),
                max_iter=max(self.epochs, 100),
                early_stopping=True,
                n_iter_no_change=20,
                random_state=self.random_state,
            )
            self.model.fit(x, y)
        return self

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        """Return one probability per digit class 0 through 9."""
        if self.model is None:
            raise RuntimeError("call fit() before predict_proba()")
        x = np.asarray(images, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self.input_size:
            raise ValueError(f"images must be flattened to {self.input_size} pixels")
        probabilities = self.model.predict(x, verbose=0) if tf is not None else self.model.predict_proba(x)
        # sklearn may omit a class only for an unusual training subset.
        if tf is None and self.model.classes_.tolist() != list(range(10)):
            complete = np.zeros((len(x), 10), dtype=np.float64)
            complete[:, self.model.classes_.astype(int)] = probabilities
            probabilities = complete
        return np.asarray(probabilities)

    def predict(self, images: np.ndarray) -> np.ndarray:
        """Return the most likely digit for each image."""
        return self.predict_proba(images).argmax(axis=1)

    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> dict[str, object]:
        """Return held-out accuracy, confusion matrix, and per-digit metrics."""
        labels = np.asarray(y_test, dtype=np.int64).reshape(-1)
        predictions = self.predict(x_test)
        if labels.size != predictions.size:
            raise ValueError("test images and labels must have matching lengths")
        return {
            "accuracy": float(accuracy_score(labels, predictions)),
            "confusion_matrix": confusion_matrix(labels, predictions, labels=np.arange(10)),
            "classification_report": classification_report(
                labels,
                predictions,
                labels=np.arange(10),
                target_names=[str(digit) for digit in range(10)],
                zero_division=0,
            ),
            "predictions": predictions,
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--dataset",
        choices=("auto", "mnist", "digits"),
        default="auto",
        help="auto uses MNIST when TensorFlow is present, otherwise bundled digits",
    )
    parser.add_argument("--examples", type=int, default=10, help="number of sample predictions to display")
    args = parser.parse_args(argv)
    if args.examples < 1:
        parser.error("--examples must be positive")

    use_mnist = args.dataset == "mnist" or (args.dataset == "auto" and tf is not None)
    classifier = HandwrittenDigitClassifier(epochs=args.epochs, batch_size=args.batch_size)
    x_train, y_train, x_test, y_test = classifier.load_data(use_mnist)
    classifier.dataset_name = "MNIST" if use_mnist else "scikit-learn handwritten digits (8x8 fallback)"
    classifier.fit(x_train, y_train)
    metrics = classifier.evaluate(x_test, y_test)

    print(f"Dataset: {classifier.dataset_name}")
    print(f"Training samples: {len(y_train)} | Test samples: {len(y_test)} | Input size: {classifier.input_size}")
    print(f"Architecture: {classifier.input_size}-64-32-10 | Backend: {classifier.backend}")
    print(f"Test accuracy: {metrics['accuracy']:.4f}")
    print("\nConfusion matrix (rows=true digit, columns=predicted digit):")
    print(metrics["confusion_matrix"])
    print("\nPer-digit classification report:")
    print(metrics["classification_report"])
    predictions = metrics["predictions"]
    print("Sample predictions (true -> predicted):")
    for actual, predicted in zip(y_test[: args.examples], predictions[: args.examples]):
        print(f"  {actual} -> {predicted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
