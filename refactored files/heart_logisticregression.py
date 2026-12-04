"""Classify handwritten digits with multinomial logistic regression.

Run from this directory::

    python CaseSTudy_LogisticRegression.py

When TensorFlow is installed, the script loads the notebook's MNIST data. If
not, it uses scikit-learn's bundled 8x8 handwritten digit dataset for an
offline run. The output identifies the dataset in use. Test images remain
numeric flattened pixel arrays; only class labels are categorical targets.

Dependencies: NumPy and scikit-learn. TensorFlow is optional for MNIST loading.
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

try:
    import tensorflow as tf
except ImportError:
    tf = None


class DigitLogisticRegression:
    """Fit and evaluate multiclass logistic regression on digit images."""

    def __init__(self, random_state: int = 42, max_iter: int = 500, C: float = 1.0) -> None:
        if max_iter < 1 or C <= 0:
            raise ValueError("max_iter and C must be positive")
        self.random_state = random_state
        self.max_iter = max_iter
        self.C = C
        self.model = LogisticRegression(
            solver="lbfgs",
            C=C,
            max_iter=max_iter,
            random_state=random_state,
        )

    @staticmethod
    def load_data(use_mnist: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        """Load MNIST via Keras or bundled sklearn digits as offline fallback."""
        if use_mnist:
            if tf is None:
                raise RuntimeError("MNIST loading requires TensorFlow; use --dataset digits for offline data")
            (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
            x_train = x_train.reshape(-1, 784).astype(np.float32) / 255.0
            x_test = x_test.reshape(-1, 784).astype(np.float32) / 255.0
            return x_train, y_train.astype(np.int64), x_test, y_test.astype(np.int64), "MNIST (28x28)"

        digits = load_digits()
        x_train, x_test, y_train, y_test = train_test_split(
            digits.data.astype(np.float32) / 16.0,
            digits.target.astype(np.int64),
            test_size=0.2,
            random_state=42,
            stratify=digits.target,
        )
        return x_train, y_train, x_test, y_test, "scikit-learn handwritten digits (8x8 fallback)"

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "DigitLogisticRegression":
        """Train the multiclass classifier on flattened normalized pixels."""
        x = np.asarray(x_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if x.ndim != 2 or x.shape[0] != y.size or x.shape[0] < 10:
            raise ValueError("training images must be 2D and align with at least ten labels")
        if not np.isfinite(x).all() or not set(np.unique(y)).issubset(set(range(10))):
            raise ValueError("pixels must be finite and labels must be digits from 0 to 9")
        self.input_size = x.shape[1]
        self.model.fit(x, y)
        return self

    def predict(self, images: np.ndarray) -> np.ndarray:
        """Predict one digit label per flattened image."""
        x = np.asarray(images, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self.input_size:
            raise ValueError(f"images must be flattened to {self.input_size} pixel values")
        return self.model.predict(x)

    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> dict[str, object]:
        """Return held-out accuracy, log loss, confusion matrix, and class report."""
        labels = np.asarray(y_test, dtype=np.int64).reshape(-1)
        x = np.asarray(x_test, dtype=np.float64)
        predictions = self.predict(x)
        probabilities = self.model.predict_proba(x)
        if labels.size != predictions.size:
            raise ValueError("test images and labels must have matching lengths")
        return {
            "accuracy": float(accuracy_score(labels, predictions)),
            "log_loss": float(log_loss(labels, probabilities, labels=np.arange(10))),
            "macro_roc_auc_ovr": float(roc_auc_score(labels, probabilities, labels=np.arange(10), multi_class="ovr", average="macro")),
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
    parser.add_argument("--dataset", choices=("auto", "mnist", "digits"), default="auto")
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--C", type=float, default=1.0, help="inverse regularization strength")
    parser.add_argument("--examples", type=int, default=10)
    args = parser.parse_args(argv)
    if args.examples < 1:
        parser.error("--examples must be positive")

    use_mnist = args.dataset == "mnist" or (args.dataset == "auto" and tf is not None)
    x_train, y_train, x_test, y_test, dataset_name = DigitLogisticRegression.load_data(use_mnist)
    classifier = DigitLogisticRegression(max_iter=args.max_iter, C=args.C).fit(x_train, y_train)
    results = classifier.evaluate(x_test, y_test)

    print(f"Dataset: {dataset_name}")
    print(f"Training images: {len(y_train)} | Test images: {len(y_test)} | Flattened pixels: {classifier.input_size}")
    print("Model: multiclass logistic regression (LBFGS)")
    print(f"Test accuracy: {results['accuracy']:.4f}")
    print(f"Test log loss: {results['log_loss']:.4f}")
    print(f"Macro ROC AUC (one-vs-rest): {results['macro_roc_auc_ovr']:.4f}")
    print("\nConfusion matrix (rows=true digit, columns=predicted digit):")
    print(results["confusion_matrix"])
    print("\nPer-digit classification report:")
    print(results["classification_report"])
    print("Sample predictions (true -> predicted):")
    for actual, predicted in zip(y_test[: args.examples], results["predictions"][: args.examples]):
        print(f"  {actual} -> {predicted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
