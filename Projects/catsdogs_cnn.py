"""Cat/dog image classification with a compact CNN and runnable fallback.

Expected dataset layout::

    PetImages/Cat/*.jpg
    PetImages/Dog/*.jpg

Run from this directory with ``python Dog_or_Cat_CNN.py`` or pass
``--data-dir PATH``. The model resizes images to 64 x 64. When TensorFlow is
installed, the script trains a convolutional neural network. If it is absent,
the script runs an MLP image-classification baseline on flattened resized
pixels, so the example remains executable without silently claiming that the
fallback is a CNN.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class CatDogCNNClassifier:
    """Load labeled folders, train a CNN (or MLP fallback), and evaluate it."""

    IMAGE_SIZE = (64, 64)
    CLASS_NAMES = ("Cat", "Dog")
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, test_size: float = 0.25, random_state: int = 42) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        self.test_size = test_size
        self.random_state = random_state
        self.model = None
        self.backend = ""

    @classmethod
    def load_images(cls, data_dir: str | Path) -> tuple[np.ndarray, np.ndarray, list[Path]]:
        """Load Cat and Dog subfolders as normalized RGB images and labels."""
        root = Path(data_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Image dataset directory not found: {root}")
        images: list[np.ndarray] = []
        labels: list[int] = []
        paths: list[Path] = []
        for label, class_name in enumerate(cls.CLASS_NAMES):
            class_dir = root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Expected class folder: {class_dir}")
            for path in sorted(class_dir.iterdir()):
                if not path.is_file() or path.suffix.lower() not in cls.IMAGE_EXTENSIONS:
                    continue
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    continue  # Ignore corrupt or unreadable images.
                image = cv2.resize(image, cls.IMAGE_SIZE, interpolation=cv2.INTER_AREA)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                images.append(image)
                labels.append(label)
                paths.append(path)
        if not images:
            raise ValueError(f"No readable image files found under {root}")
        label_array = np.asarray(labels, dtype=np.int64)
        counts = np.bincount(label_array, minlength=2)
        if np.min(counts) < 2:
            raise ValueError("At least two readable images per class are required for a stratified split")
        return np.stack(images), label_array, paths

    @staticmethod
    def _tensorflow_available() -> bool:
        try:
            import tensorflow  # noqa: F401
            return True
        except ImportError:
            return False

    def _build_cnn(self):
        """Construct the notebook-style Conv2D and pooling network."""
        from tensorflow import keras
        layers = keras.layers
        model = keras.Sequential([
            keras.Input(shape=(*self.IMAGE_SIZE, 3)),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu", kernel_initializer="he_uniform"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu", kernel_initializer="he_uniform"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            layers.Conv2D(128, (3, 3), padding="same", activation="relu", kernel_initializer="he_uniform"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            layers.Conv2D(256, (3, 3), padding="same", activation="relu", kernel_initializer="he_uniform"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            layers.Flatten(),
            layers.Dense(128, activation="relu", kernel_initializer="he_uniform"),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid"),
        ])
        optimizer = keras.optimizers.SGD(learning_rate=0.001, momentum=0.9)
        model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])
        return model

    def fit(self, images: np.ndarray, labels: Sequence[int], epochs: int = 20, batch_size: int = 32) -> "CatDogCNNClassifier":
        """Make a stratified validation split and fit the selected model."""
        x = np.asarray(images, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        if x.ndim != 4 or x.shape[1:] != (*self.IMAGE_SIZE, 3):
            raise ValueError(f"images must have shape (n, {self.IMAGE_SIZE[0]}, {self.IMAGE_SIZE[1]}, 3)")
        if len(x) != len(y) or set(np.unique(y)) != {0, 1}:
            raise ValueError("images and binary labels must align and contain both classes")
        if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("images must contain finite RGB values normalized to [0, 1]")
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        self._y_test, self._train_size = y_test, len(y_train)
        if self._tensorflow_available():
            import tensorflow as tf
            tf.keras.utils.set_random_seed(self.random_state)
            self.model = self._build_cnn()
            self.backend = "TensorFlow/Keras CNN"
            self.model.fit(
                x_train, y_train, validation_split=0.15, epochs=epochs,
                batch_size=batch_size, verbose=0,
            )
            self._x_test = x_test
        else:
            # This executable fallback retains the class workflow but is an MLP,
            # not a convolutional network. Flatten the resized pixels and scale
            # them before fitting a compact neural-network baseline.
            x_train_flat = x_train.reshape(len(x_train), -1)
            self._x_test = x_test.reshape(len(x_test), -1)
            self.model = Pipeline([
                ("scale", StandardScaler()),
                ("mlp", MLPClassifier(
                    hidden_layer_sizes=(128,), activation="relu", solver="adam",
                    batch_size=batch_size, max_iter=epochs, early_stopping=True,
                    n_iter_no_change=8, random_state=self.random_state,
                )),
            ])
            self.model.fit(x_train_flat, y_train)
            self.backend = "scikit-learn MLP fallback (not CNN)"
        return self

    def evaluate(self) -> dict[str, object]:
        """Return held-out image classification metrics."""
        if self.model is None or not hasattr(self, "_x_test"):
            raise RuntimeError("call fit() before evaluate()")
        if self.backend == "TensorFlow/Keras CNN":
            probabilities = np.asarray(self.model.predict(self._x_test, verbose=0)).reshape(-1)
            predictions = (probabilities >= 0.5).astype(np.int64)
        else:
            predictions = self.model.predict(self._x_test)
            probabilities = self.model.predict_proba(self._x_test)[:, 1]
        return {
            "accuracy": accuracy_score(self._y_test, predictions),
            "precision": precision_score(self._y_test, predictions, zero_division=0),
            "recall": recall_score(self._y_test, predictions, zero_division=0),
            "f1": f1_score(self._y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(self._y_test, probabilities),
            "average_precision": average_precision_score(self._y_test, probabilities),
            "confusion_matrix": confusion_matrix(self._y_test, predictions, labels=[0, 1]),
            "classification_report": classification_report(
                self._y_test, predictions, labels=[0, 1],
                target_names=["cat", "dog"], zero_division=0,
            ),
        }

    def predict_image(self, image_path: str | Path) -> tuple[str, float]:
        """Predict cat/dog and dog probability for one image file."""
        if self.model is None:
            raise RuntimeError("call fit() before predict_image()")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to read image: {image_path}")
        image = cv2.resize(image, self.IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image = image[np.newaxis, ...]
        if self.backend == "TensorFlow/Keras CNN":
            dog_probability = float(self.model.predict(image, verbose=0).reshape(-1)[0])
        else:
            dog_probability = float(self.model.predict_proba(image.reshape(1, -1))[0, 1])
        label = "Dog" if dog_probability >= 0.5 else "Cat"
        return label, dog_probability


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", help="folder containing Cat/ and Dog/ subfolders")
    parser.add_argument("--epochs", type=int, default=20, help="training epochs/iterations (default: 20)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--predict", help="optional path to a single image to classify")
    args = parser.parse_args(argv)
    data_dir = Path(args.data_dir) if args.data_dir else Path(__file__).with_name("PetImages")
    images, labels, paths = CatDogCNNClassifier.load_images(data_dir)
    classifier = CatDogCNNClassifier().fit(images, labels, epochs=args.epochs, batch_size=args.batch_size)
    metrics = classifier.evaluate()
    counts = dict(zip(*np.unique([p.parent.name for p in paths], return_counts=True)))
    print(f"Dataset: {data_dir}")
    print(f"Readable images: {len(labels):,} | Class counts: {counts} | Image size: {CatDogCNNClassifier.IMAGE_SIZE}")
    print(f"Backend: {classifier.backend} | Train rows: {classifier._train_size} | Test rows: {len(classifier._y_test)}")
    print("Metrics (positive class: dog):")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
        print(f"  {key.replace('_', ' ').title()}: {metrics[key]:.4f}")
    print("Confusion matrix (rows=true, columns=predicted; cat, dog):")
    print(metrics["confusion_matrix"])
    print("Classification report:")
    print(metrics["classification_report"])
    if args.predict:
        label, dog_probability = classifier.predict_image(args.predict)
        print(f"Prediction for {args.predict}: {label} (dog probability {dog_probability:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
