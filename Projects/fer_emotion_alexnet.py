"""FER facial-expression classification based on the FER_Alex notebook.

Expected CSV is the FER2013/ICML format with ``emotion`` and ``pixels``
columns, where pixels are 2,304 space-separated grayscale values. Pass it with
``--csv PATH``. If TensorFlow is installed, the script trains the notebook's
CNN architecture; otherwise, an explicitly reported scikit-learn MLP baseline
is used. Labels are: 0 Anger, 1 Disgust, 2 Fear, 3 Happy, 4 Sad, 5 Surprise,
6 Neutral.

Run::

    python FER_Alex_Emotion_Classifier.py --csv icml_face_data.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


class FEREmotionClassifier:
    """Load FER pixel rows and train/evaluate a CNN or MLP fallback."""

    LABELS = ("Anger", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral")
    IMAGE_SHAPE = (48, 48, 1)

    def __init__(self, test_size: float = 0.20, random_state: int = 0, backend: str = "auto") -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        if backend not in {"auto", "cnn", "mlp"}:
            raise ValueError("backend must be 'auto', 'cnn', or 'mlp'")
        self.test_size = test_size
        self.random_state = random_state
        self.requested_backend = backend
        self.backend = ""
        self.model = None

    @classmethod
    def load_data(cls, csv_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
        """Read FER2013 pixels robustly from a CSV with or without a header."""
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"FER dataset CSV not found: {path}")
        frame = pd.read_csv(path, header=None)
        first_row = [str(value).strip().casefold() for value in frame.iloc[0].tolist()]
        if len(first_row) >= 2 and first_row[0] == "emotion" and first_row[1] == "pixels":
            frame = frame.iloc[1:].reset_index(drop=True)
        if frame.shape[1] < 2:
            raise ValueError("FER CSV needs at least an emotion and pixels column")
        raw_labels = pd.to_numeric(frame.iloc[:, 0], errors="coerce")
        raw_pixels = frame.iloc[:, 1]
        valid = raw_labels.notna() & raw_pixels.notna()
        raw_labels = raw_labels.loc[valid].astype(int).to_numpy()
        raw_pixels = raw_pixels.loc[valid].astype(str)
        if len(raw_labels) == 0:
            raise ValueError("FER CSV contains no valid labeled rows")
        if np.any((raw_labels < 0) | (raw_labels >= len(cls.LABELS))):
            raise ValueError("Emotion labels must be integers from 0 through 6")
        pixel_rows: list[np.ndarray] = []
        retained_labels: list[int] = []
        for label, pixel_text in zip(raw_labels, raw_pixels):
            try:
                values = np.fromstring(pixel_text, sep=" ", dtype=np.float32)
            except ValueError:
                continue
            if values.size == 48 * 48 and np.isfinite(values).all():
                pixel_rows.append(values)
                retained_labels.append(int(label))
        if not pixel_rows:
            raise ValueError("No rows with exactly 2,304 valid pixel values were found")
        images = np.stack(pixel_rows).reshape(-1, *cls.IMAGE_SHAPE) / 255.0
        labels = np.asarray(retained_labels, dtype=np.int64)
        present, counts = np.unique(labels, return_counts=True)
        if len(present) < 2 or np.min(counts) < 2:
            raise ValueError("At least two examples from each of two or more classes are required")
        return images.astype(np.float32), labels

    @staticmethod
    def tensorflow_available() -> bool:
        try:
            import tensorflow  # noqa: F401
            return True
        except ImportError:
            return False

    @staticmethod
    def _build_cnn():
        """Create the source notebook's 6/16/64-filter convolutional network."""
        from tensorflow import keras
        layers = keras.layers
        model = keras.Sequential([
            keras.Input(shape=(48, 48, 1)),
            layers.Conv2D(6, (5, 5), padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(16, (5, 5), padding="same", activation="relu"),
            layers.Activation("relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(7, activation="softmax"),
        ])
        model.compile(optimizer="RMSprop", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    def fit(self, images: np.ndarray, labels: Sequence[int], epochs: int = 40, batch_size: int = 32) -> "FEREmotionClassifier":
        """Make one stratified test split and train the requested backend."""
        x = np.asarray(images, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        if x.ndim != 4 or x.shape[1:] != self.IMAGE_SHAPE:
            raise ValueError(f"images must have shape (n, {self.IMAGE_SHAPE})")
        if len(x) != len(y) or not set(np.unique(y)).issubset(set(range(7))) or len(np.unique(y)) < 2:
            raise ValueError("images and labels must align and use at least two FER class IDs 0..6")
        if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("pixel arrays must be finite and normalized to [0, 1]")
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        class_counts = np.bincount(y, minlength=7)
        if np.any(class_counts[class_counts > 0] < 2):
            raise ValueError("each represented class needs at least two examples for stratification")
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        self._x_test, self._y_test = x_test, y_test
        self._train_size = len(y_train)
        has_tensorflow = self.tensorflow_available()
        if self.requested_backend == "cnn" and not has_tensorflow:
            raise RuntimeError("TensorFlow is required for --backend cnn; install tensorflow or use --backend mlp")
        if self.requested_backend == "mlp" or not has_tensorflow:
            self.backend = "scikit-learn MLP fallback (not CNN)"
            self.model = MLPClassifier(
                hidden_layer_sizes=(128,), activation="relu", solver="adam",
                batch_size=batch_size, max_iter=epochs, early_stopping=True,
                n_iter_no_change=8, random_state=self.random_state,
            )
            self.model.fit(x_train.reshape(len(x_train), -1), y_train)
            self._x_test_model = x_test.reshape(len(x_test), -1)
        else:
            import tensorflow as tf
            tf.keras.utils.set_random_seed(self.random_state)
            self.backend = "TensorFlow/Keras CNN"
            self.model = self._build_cnn()
            augmenter = tf.keras.preprocessing.image.ImageDataGenerator(
                width_shift_range=0.1, height_shift_range=0.1, horizontal_flip=True,
                fill_mode="nearest",
            )
            augmenter.fit(x_train)
            self.model.fit(
                augmenter.flow(x_train, y_train, batch_size=batch_size),
                validation_data=(x_test, y_test), epochs=epochs, verbose=0,
            )
            self._x_test_model = x_test
        return self

    def evaluate(self) -> dict[str, object]:
        """Return overall, macro-average, and per-class held-out metrics."""
        if self.model is None or not hasattr(self, "_x_test_model"):
            raise RuntimeError("call fit() before evaluate()")
        if self.backend == "TensorFlow/Keras CNN":
            probabilities = np.asarray(self.model.predict(self._x_test_model, verbose=0))
        else:
            probabilities = self.model.predict_proba(self._x_test_model)
        predictions = probabilities.argmax(axis=1)
        true_labels = np.unique(self._y_test)
        result: dict[str, object] = {
            "accuracy": accuracy_score(self._y_test, predictions),
            "balanced_accuracy": balanced_accuracy_score(self._y_test, predictions),
            "macro_precision": precision_score(self._y_test, predictions, average="macro", zero_division=0),
            "macro_recall": recall_score(self._y_test, predictions, average="macro", zero_division=0),
            "macro_f1": f1_score(self._y_test, predictions, average="macro", zero_division=0),
            "weighted_f1": f1_score(self._y_test, predictions, average="weighted", zero_division=0),
            "confusion_matrix": confusion_matrix(self._y_test, predictions, labels=np.arange(7)),
            "classification_report": classification_report(
                self._y_test, predictions, labels=np.arange(7), target_names=self.LABELS,
                zero_division=0,
            ),
        }
        if len(true_labels) > 1:
            selected_probabilities = probabilities[:, true_labels]
            selected_probabilities = selected_probabilities / selected_probabilities.sum(axis=1, keepdims=True)
            result["roc_auc_ovr_macro"] = roc_auc_score(
                self._y_test, selected_probabilities, labels=true_labels,
                multi_class="ovr", average="macro",
            )
        else:
            result["roc_auc_ovr_macro"] = float("nan")
        return result

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return predicted emotion names and class probabilities for image arrays."""
        if self.model is None:
            raise RuntimeError("call fit() before predict()")
        x = np.asarray(images, dtype=np.float32)
        if x.ndim == 3:
            x = x[np.newaxis, ...]
        if x.ndim != 4 or x.shape[1:] != self.IMAGE_SHAPE:
            raise ValueError(f"images must have shape (n, {self.IMAGE_SHAPE})")
        model_input = x if self.backend == "TensorFlow/Keras CNN" else x.reshape(len(x), -1)
        probabilities = np.asarray(self.model.predict(model_input, verbose=0)) if self.backend == "TensorFlow/Keras CNN" else self.model.predict_proba(model_input)
        predicted_ids = probabilities.argmax(axis=1)
        return np.asarray(self.LABELS)[predicted_ids], probabilities


def main(argv: Optional[Sequence[str]] = None) -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=script_dir / "icml_face_data.csv", help="FER2013/ICML pixel CSV")
    parser.add_argument("--backend", choices=("auto", "cnn", "mlp"), default="auto")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)
    images, labels = FEREmotionClassifier.load_data(args.csv)
    classifier = FEREmotionClassifier(backend=args.backend).fit(
        images, labels, epochs=args.epochs, batch_size=args.batch_size,
    )
    metrics = classifier.evaluate()
    counts = {FEREmotionClassifier.LABELS[label]: int(count) for label, count in zip(*np.unique(labels, return_counts=True))}
    print(f"Dataset: {args.csv}")
    print(f"Images: {len(labels):,} | Image shape: {FEREmotionClassifier.IMAGE_SHAPE} | Class counts: {counts}")
    print(f"Backend: {classifier.backend} | Train rows: {classifier._train_size:,} | Test rows: {len(classifier._y_test):,}")
    for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "roc_auc_ovr_macro"):
        print(f"{key.replace('_', ' ').title()}: {metrics[key]:.4f}")
    print("Confusion matrix (rows=true, columns=predicted; FER class order):")
    print(metrics["confusion_matrix"])
    print("Classification report:")
    print(metrics["classification_report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
