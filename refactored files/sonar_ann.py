"""Classify sonar returns as rock or mine with a three-hidden-layer ANN.

Run from this directory::

    python Sonar_Rock_vs_Mine_ANN.py

The script reads ``sonar.csv`` beside itself. The notebook's 60-30-15 ANN,
Adam optimizer, and 100 epochs are preserved when TensorFlow is installed.
Otherwise scikit-learn's MLPClassifier runs a matching ANN architecture.

Labels: R = rock (0), M = mine (1). This example is for education, not an
operational sonar system.

Dependencies: pandas, NumPy, and scikit-learn. TensorFlow is optional.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

try:
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense
except ImportError:
    Sequential = None  # type: ignore[assignment,misc]
    Dense = None  # type: ignore[assignment,misc]


class SonarANNClassifier:
    """Train and evaluate an ANN for rock/mine discrimination."""

    def __init__(self, test_size: float = 0.2, random_state: int = 42, epochs: int = 100) -> None:
        if not 0 < test_size < 1 or epochs < 1:
            raise ValueError("test_size must be in (0, 1) and epochs must be positive")
        self.test_size = test_size
        self.random_state = random_state
        self.epochs = epochs
        self.scaler = StandardScaler()
        self.model = None
        self.backend = "TensorFlow/Keras" if Sequential is not None else "scikit-learn MLP fallback"

    @staticmethod
    def load_data(csv_path: Optional[str | Path] = None) -> tuple[np.ndarray, np.ndarray]:
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'sonar.csv'
        if not path.is_file():
            raise FileNotFoundError(f"Sonar CSV not found: {path}")
        frame = pd.read_csv(path)
        if frame.shape[1] != 61:
            frame = pd.read_csv(path, header=None)
        if frame.shape[1] != 61:
            raise ValueError(f"expected 60 sonar measurements and one label column; got {frame.shape[1]} columns")
        features = frame.iloc[:, :60].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
        labels_raw = frame.iloc[:, 60].astype(str).str.strip().str.upper()
        mapping = {"R": 0, "ROCK": 0, "M": 1, "MINE": 1}
        labels = labels_raw.map(mapping)
        if labels.isna().any():
            raise ValueError("sonar labels must be R/rock or M/mine")
        if not np.isfinite(features).all() or np.unique(labels).size != 2:
            raise ValueError("sonar features must be finite and data must contain both classes")
        return features, labels.to_numpy(dtype=np.int64)

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "SonarANNClassifier":
        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        if x.ndim != 2 or x.shape[1] != 60 or x.shape[0] != y.size:
            raise ValueError("features must have shape (n, 60) and align with labels")
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )
        x_train = self.scaler.fit_transform(x_train)
        self._x_test = self.scaler.transform(x_test)
        self._y_test = y_test
        self._y_train = y_train
        if Sequential is not None:
            import tensorflow as tf

            tf.keras.utils.set_random_seed(self.random_state)
            self.model = Sequential(
                [
                    Dense(60, activation="relu", input_shape=(60,)),
                    Dense(30, activation="relu"),
                    Dense(15, activation="relu"),
                    Dense(1, activation="sigmoid"),
                ]
            )
            self.model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
            self.history = self.model.fit(
                x_train,
                y_train,
                epochs=self.epochs,
                batch_size=32,
                validation_split=0.1,
                verbose=0,
            )
        else:
            self.model = MLPClassifier(
                hidden_layer_sizes=(60, 30, 15),
                activation="relu",
                solver="adam",
                batch_size=32,
                max_iter=max(self.epochs, 300),
                random_state=self.random_state,
            )
            self.model.fit(x_train, y_train)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("call fit() before predict_proba()")
        values = np.asarray(features, dtype=np.float32)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != 60:
            raise ValueError("each sonar sample must contain 60 measurements")
        scaled = self.scaler.transform(values)
        if Sequential is not None:
            return self.model.predict(scaled, verbose=0).reshape(-1)
        mine_column = int(np.flatnonzero(self.model.classes_ == 1)[0])
        return self.model.predict_proba(scaled)[:, mine_column]

    def predict(self, features: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        return (self.predict_proba(features) >= threshold).astype(np.int64)

    def evaluate(self) -> dict[str, object]:
        if self.model is None:
            raise RuntimeError("call fit() before evaluate()")
        probabilities = self.predict_proba(self._x_test)
        predictions = (probabilities >= 0.5).astype(np.int64)
        return {
            "accuracy": float(accuracy_score(self._y_test, predictions)),
            "precision_mine": float(precision_score(self._y_test, predictions, zero_division=0)),
            "recall_mine": float(recall_score(self._y_test, predictions, zero_division=0)),
            "specificity_rock": float(recall_score(self._y_test, predictions, pos_label=0, zero_division=0)),
            "f1_mine": float(f1_score(self._y_test, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(self._y_test, probabilities)),
            "confusion_matrix": confusion_matrix(self._y_test, predictions, labels=[0, 1]),
            "report": classification_report(
                self._y_test,
                predictions,
                labels=[0, 1],
                target_names=["rock", "mine"],
                zero_division=0,
            ),
        }

    def predict_one(self, measurements: Sequence[float]) -> dict[str, object]:
        values = np.asarray(measurements, dtype=np.float32)
        if values.shape != (60,):
            raise ValueError("provide exactly 60 sonar measurements")
        probability = float(self.predict_proba(values)[0])
        label = "mine" if probability >= 0.5 else "rock"
        return {"label": label, "mine_probability": probability}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to sonar.csv")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args(argv)
    features, labels = SonarANNClassifier.load_data(args.csv)
    classifier = SonarANNClassifier(epochs=args.epochs).fit(features, labels)
    results = classifier.evaluate()
    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'sonar.csv'}")
    print(f"Samples: {len(labels)} | Features per sample: {features.shape[1]} | Rocks: {(labels == 0).sum()} | Mines: {(labels == 1).sum()}")
    print(f"ANN: 60-30-15-1, Adam, binary cross-entropy | Backend: {classifier.backend}")
    print("\nHeld-out metrics (mine is the positive class):")
    for key in ("accuracy", "precision_mine", "recall_mine", "specificity_rock", "f1_mine", "roc_auc"):
        print(f"  {key.replace('_', ' ').title()}: {results[key]:.4f}")
    print("Confusion matrix (rows=true, columns=predicted; rock, mine):")
    print(results["confusion_matrix"])
    print("Classification report:")
    print(results["report"])
    print("Example prediction for the first signal:")
    print(classifier.predict_one(features[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
