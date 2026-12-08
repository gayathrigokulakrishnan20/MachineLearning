"""Classify sonar returns as rock or mine with a multilayer perceptron.

The source notebook names a TensorFlow/Keras network with 60, 30, and 15
hidden units. This runnable version uses scikit-learn's MLPClassifier with
the same hidden-layer widths so it works in environments without TensorFlow.
It expects ``sonar.csv`` beside this script (or pass ``--csv``).

Run::

    python Detect_Mine_With_Keras.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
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
from sklearn.preprocessing import LabelEncoder, StandardScaler


class SonarMineClassifier:
    """Train, evaluate, and use an ANN-style MLP for sonar classification."""

    TARGET = "Class"

    def __init__(self, test_size: float = 0.20, random_state: int = 42) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        self.test_size = test_size
        self.random_state = random_state
        self.label_encoder = LabelEncoder()
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("neural_network", MLPClassifier(
                hidden_layer_sizes=(60, 30, 15),
                activation="relu",
                solver="adam",
                alpha=0.0001,
                batch_size=32,
                learning_rate_init=0.001,
                max_iter=1500,
                early_stopping=True,
                n_iter_no_change=40,
                validation_fraction=0.15,
                random_state=random_state,
            )),
        ])

    @classmethod
    def load_data(cls, csv_path: Optional[str | Path] = None) -> tuple[pd.DataFrame, np.ndarray]:
        """Read sonar features and Rock/Mine labels, validating the input."""
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'sonar.csv'
        if not path.is_file():
            raise FileNotFoundError(f"Sonar dataset not found: {path}")
        frame = pd.read_csv(path)
        if cls.TARGET not in frame:
            # Standard UCI Sonar data has 60 features and an unlabeled final column.
            if frame.shape[1] == 61:
                frame = frame.copy()
                frame.columns = [*[f"attribute_{i}" for i in range(1, 61)], cls.TARGET]
            else:
                raise ValueError("Dataset must have a 'Class' target column (or 60 features plus one target column)")
        features = frame.drop(columns=[cls.TARGET]).apply(pd.to_numeric, errors="coerce")
        if features.isna().any().any() or not np.isfinite(features.to_numpy(dtype=float)).all():
            raise ValueError("Sonar feature columns must contain only finite numeric values")
        labels = frame[cls.TARGET].astype(str).str.strip().str.title()
        if set(labels.unique()) != {"Mine", "Rock"}:
            raise ValueError("Class values must contain exactly 'Rock' and 'Mine'")
        return features, labels.to_numpy()

    def fit(self, features: pd.DataFrame | np.ndarray, labels: Sequence[str]) -> "SonarMineClassifier":
        """Split, standardize, and train the network on the training partition."""
        x = np.asarray(features, dtype=np.float64)
        raw_y = np.asarray(labels, dtype=str).reshape(-1)
        if x.ndim != 2 or x.shape[0] != raw_y.size or x.shape[0] < 10:
            raise ValueError("features must be a 2D array aligned with at least 10 labels")
        if x.shape[1] != 60:
            raise ValueError(f"expected 60 sonar features, got {x.shape[1]}")
        if not np.isfinite(x).all():
            raise ValueError("features must contain only finite numeric values")
        y = self.label_encoder.fit_transform(raw_y)
        if len(self.label_encoder.classes_) != 2 or set(self.label_encoder.classes_) != {"Mine", "Rock"}:
            raise ValueError("labels must include both Rock and Mine")
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        self.model.fit(x_train, y_train)
        self._x_test, self._y_test = x_test, y_test
        self._train_size = len(y_train)
        return self

    def evaluate(self) -> dict[str, object]:
        """Compute class metrics on the untouched test split."""
        if not hasattr(self, "_x_test"):
            raise RuntimeError("call fit() before evaluate()")
        predictions = self.model.predict(self._x_test)
        probabilities = self.model.predict_proba(self._x_test)[:, 1]
        positive_label = int(np.flatnonzero(self.label_encoder.classes_ == "Mine")[0])
        binary_truth = (self._y_test == positive_label).astype(int)
        binary_predictions = (predictions == positive_label).astype(int)
        return {
            "accuracy": accuracy_score(self._y_test, predictions),
            "precision": precision_score(binary_truth, binary_predictions, zero_division=0),
            "recall": recall_score(binary_truth, binary_predictions, zero_division=0),
            "f1": f1_score(binary_truth, binary_predictions, zero_division=0),
            "roc_auc": roc_auc_score(binary_truth, probabilities if positive_label == 1 else 1 - probabilities),
            "average_precision": average_precision_score(binary_truth, probabilities if positive_label == 1 else 1 - probabilities),
            "confusion_matrix": confusion_matrix(
                self._y_test, predictions, labels=self.label_encoder.transform(["Rock", "Mine"])
            ),
            "classification_report": classification_report(
                self._y_test, predictions,
                labels=self.label_encoder.transform(["Rock", "Mine"]),
                target_names=["Rock", "Mine"], zero_division=0,
            ),
        }

    def predict(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict the string class labels ``Rock`` or ``Mine``."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != 60:
            raise ValueError("features must contain 60 sonar measurements per row")
        return self.label_encoder.inverse_transform(self.model.predict(x))

    def predict_proba(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return probabilities in the model's encoded class order."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != 60:
            raise ValueError("features must contain 60 sonar measurements per row")
        return self.model.predict_proba(x)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to a sonar CSV")
    args = parser.parse_args(argv)

    features, labels = SonarMineClassifier.load_data(args.csv)
    classifier = SonarMineClassifier().fit(features, labels)
    metrics = classifier.evaluate()
    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'sonar.csv'}")
    print(f"Samples: {len(labels)} | Features: {features.shape[1]} | Classes: {dict(zip(*np.unique(labels, return_counts=True)))}")
    print(f"Train rows: {classifier._train_size} | Test rows: {len(classifier._y_test)}")
    print("Network: 60 sonar inputs -> 60 -> 30 -> 15 -> 2 output classes (ReLU hidden layers)")
    print("Metrics (positive class: Mine):")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
        print(f"  {key.replace('_', ' ').title()}: {metrics[key]:.4f}")
    print("Confusion matrix (rows=true, columns=predicted; Rock, Mine):")
    print(metrics["confusion_matrix"])
    print("Classification report:")
    print(metrics["classification_report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
