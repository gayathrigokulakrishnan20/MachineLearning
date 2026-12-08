"""CIFAR-10 image classification with a VGG16 transfer-learning model.

Run from this directory::

    python Ciphar10_VGG.py

With TensorFlow installed, the script loads CIFAR-10 and uses VGG16 with
ImageNet weights. The convolutional base is frozen while the classifier head
is trained. Without TensorFlow, an offline scikit-learn handwritten-digits
fallback demonstrates the same ten-class evaluation flow; output identifies
the backend and dataset used. Use ``--dataset cifar10`` to require CIFAR-10.

Dependencies: NumPy and scikit-learn. TensorFlow is required for VGG16/CIFAR-10.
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


class Cifar10VGGClassifier:
    """Train a VGG16 classifier on CIFAR-10 or use an offline digit fallback."""

    LABELS = (
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    )

    def __init__(
        self,
        epochs: int = 10,
        batch_size: int = 64,
        weights: Optional[str] = "imagenet",
        random_state: int = 42,
    ) -> None:
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if weights not in (None, "imagenet"):
            raise ValueError("weights must be 'imagenet' or None")
        self.epochs = epochs
        self.batch_size = batch_size
        self.weights = weights
        self.random_state = random_state
        self.model = None
        self.backend = "TensorFlow/Keras VGG16" if tf is not None else "scikit-learn MLP fallback"

    @staticmethod
    def load_data(use_cifar10: bool):
        """Load CIFAR-10 through Keras or sklearn digits for offline execution."""
        if use_cifar10:
            if tf is None:
                raise RuntimeError("CIFAR-10/VGG16 requires TensorFlow; use --dataset digits for offline mode")
            (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
            return x_train, y_train.ravel().astype(np.int64), x_test, y_test.ravel().astype(np.int64), "CIFAR-10 (32x32 RGB)"

        digits = load_digits()
        x_train, x_test, y_train, y_test = train_test_split(
            digits.data.astype(np.float32) / 16.0,
            digits.target.astype(np.int64),
            test_size=0.2,
            random_state=42,
            stratify=digits.target,
        )
        return x_train, y_train, x_test, y_test, "scikit-learn handwritten digits (8x8 fallback)"

    def _build_vgg16(self):
        base = tf.keras.applications.VGG16(
            weights=self.weights,
            include_top=False,
            input_shape=(32, 32, 3),
        )
        base.trainable = False
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(32, 32, 3)),
                base,
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(512, activation="relu", name="hidden1"),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.Dense(256, activation="relu", name="hidden2"),
                tf.keras.layers.Dropout(0.3),
                tf.keras.layers.Dense(10, activation="softmax", name="predictions"),
            ]
        )
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, image_shape: tuple[int, ...]) -> "Cifar10VGGClassifier":
        """Train the VGG16 head or fallback MLP on flattened image pixels."""
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if len(x_train) != y.size or y.size < 10 or not set(np.unique(y)).issubset(set(range(10))):
            raise ValueError("training images and digit/class labels must align and have labels 0 through 9")
        self.image_shape = tuple(image_shape)

        if tf is not None and len(self.image_shape) == 3:
            if self.image_shape != (32, 32, 3):
                raise ValueError("VGG16 expects CIFAR-10 images with shape (32, 32, 3)")
            # VGG16's ImageNet weights expect RGB values in [0, 255] converted
            # to BGR and mean-centered by Keras' official preprocessing.
            x = tf.keras.applications.vgg16.preprocess_input(np.asarray(x_train, dtype=np.float32))
            self.model = self._build_vgg16()
            self.history = self.model.fit(
                x,
                y,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=0.1,
                verbose=0,
                shuffle=True,
            )
            self.input_size = None
        else:
            x = np.asarray(x_train, dtype=np.float32)
            if x.ndim > 2:
                x = x.reshape(len(x), -1)
            if x.ndim != 2 or not np.isfinite(x).all():
                raise ValueError("fallback images must be finite arrays that can be flattened")
            self.input_size = x.shape[1]
            self.model = MLPClassifier(
                hidden_layer_sizes=(128, 64),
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

    def _prepare(self, images: np.ndarray) -> np.ndarray:
        x = np.asarray(images, dtype=np.float32)
        if self.input_size is not None:
            if x.ndim == 1:
                x = x.reshape(1, -1)
            elif x.ndim > 2:
                x = x.reshape(len(x), -1)
            if x.ndim != 2 or x.shape[1] != self.input_size:
                raise ValueError(f"images must flatten to {self.input_size} values")
            return x
        if x.ndim == 3:
            x = x[np.newaxis, ...]
        if x.ndim != 4 or tuple(x.shape[1:]) != (32, 32, 3):
            raise ValueError("VGG16 input must have shape (n, 32, 32, 3)")
        return tf.keras.applications.vgg16.preprocess_input(x)

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        """Return predicted probabilities for ten classes."""
        if self.model is None:
            raise RuntimeError("call fit() before predict_proba()")
        x = self._prepare(images)
        return self.model.predict(x, verbose=0) if self.input_size is None else self.model.predict_proba(x)

    def predict(self, images: np.ndarray) -> np.ndarray:
        """Return the predicted class index for each image."""
        return self.predict_proba(images).argmax(axis=1)

    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> dict[str, object]:
        """Report held-out accuracy, macro F1, per-class scores, and confusion matrix."""
        y = np.asarray(y_test, dtype=np.int64).reshape(-1)
        predictions = self.predict(x_test)
        if predictions.size != y.size:
            raise ValueError("test images and labels must have the same number of rows")
        names = self.LABELS if self.input_size is None else tuple(str(i) for i in range(10))
        return {
            "accuracy": float(accuracy_score(y, predictions)),
            "macro_f1": float(f1_score(y, predictions, labels=np.arange(10), average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y, predictions, labels=np.arange(10)),
            "classification_report": classification_report(
                y,
                predictions,
                labels=np.arange(10),
                target_names=names,
                zero_division=0,
            ),
            "predictions": predictions,
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("auto", "cifar10", "digits"), default="auto")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    parser.add_argument("--examples", type=int, default=10)
    args = parser.parse_args(argv)
    if args.examples < 1:
        parser.error("--examples must be positive")

    use_cifar = args.dataset == "cifar10" or (args.dataset == "auto" and tf is not None)
    x_train, y_train, x_test, y_test, dataset_name = Cifar10VGGClassifier.load_data(use_cifar)
    classifier = Cifar10VGGClassifier(
        epochs=args.epochs,
        batch_size=args.batch_size,
        weights=None if args.weights == "none" else "imagenet",
    )
    classifier.fit(x_train, y_train, image_shape=tuple(x_train.shape[1:]))
    results = classifier.evaluate(x_test, y_test)

    print(f"Dataset: {dataset_name}")
    print(f"Training images: {len(y_train)} | Test images: {len(y_test)}")
    print(f"Model/backend: {classifier.backend}")
    if classifier.input_size is None:
        print(f"VGG16 weights: {args.weights} | Convolutional base: frozen during head training")
    print(f"Test accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1 score: {results['macro_f1']:.4f}")
    print("\nConfusion matrix (rows=true class, columns=predicted class):")
    print(results["confusion_matrix"])
    print("\nClassification report:")
    print(results["classification_report"])
    print("Sample predictions:")
    names = Cifar10VGGClassifier.LABELS if classifier.input_size is None else tuple(str(i) for i in range(10))
    for actual, predicted in zip(y_test[: args.examples], results["predictions"][: args.examples]):
        print(f"  {names[int(actual)]} -> {names[int(predicted)]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
