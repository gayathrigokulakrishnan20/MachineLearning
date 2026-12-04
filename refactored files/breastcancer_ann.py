"""Classify breast tumors with a two-hidden-layer artificial neural network.

Run from this directory::

    python "Breast Cancer Prediction using ANN Model.py"

The default dataset is scikit-learn's built-in Wisconsin diagnostic breast
cancer data. To use the assignment CSV instead, pass ``--csv BreastCancer.csv``.
The CSV must include a ``diagnosis`` column (M/B or malignant/benign); ``id``
and ``Unnamed: 32`` are ignored when present.

TensorFlow/Keras is used when installed. Otherwise scikit-learn's MLPClassifier
provides a runnable ANN with the same two 32-unit hidden layers. Labels are
0 = malignant and 1 = benign. This is an educational example, not a clinical
diagnostic tool.

Dependencies: NumPy, pandas, scikit-learn. TensorFlow is optional.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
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
from sklearn.preprocessing import StandardScaler

try:
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense
except ImportError:
    Sequential = None  # type: ignore[assignment,misc]
    Dense = None  # type: ignore[assignment,misc]


class BreastCancerANN:
    """Train, evaluate, and use an ANN for malignant/benign classification."""

    def __init__(self, test_size: float = 0.2, random_state: int = 42, epochs: int = 150) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        if epochs < 1:
            raise ValueError("epochs must be a positive integer")
        self.test_size = test_size
        self.random_state = random_state
        self.epochs = epochs
        self.scaler = StandardScaler()
        self.model = None
        self.backend = "TensorFlow/Keras" if Sequential is not None else "scikit-learn MLP fallback"

    @staticmethod
    def load_data(csv_path: Optional[str | Path] = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Load an assignment CSV or sklearn's built-in diagnostic dataset."""
        if csv_path is None:
            dataset = load_breast_cancer()
            # sklearn uses 0 for malignant and 1 for benign.
            return dataset.data.astype(np.float32), dataset.target.astype(np.int64), list(dataset.feature_names)

        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Breast cancer CSV not found: {path}")
        frame = pd.read_csv(path)
        if "diagnosis" not in frame.columns:
            raise ValueError("CSV must include a 'diagnosis' column")
        diagnosis = frame["diagnosis"].astype(str).str.strip().str.lower()
        labels = diagnosis.map({"m": 0, "malignant": 0, "b": 1, "benign": 1})
        if labels.isna().any():
            raise ValueError("diagnosis values must be M/B or malignant/benign")
        features = frame.drop(columns=[column for column in ("diagnosis", "id", "Unnamed: 32") if column in frame.columns])
        features = features.apply(pd.to_numeric, errors="raise")
        if features.empty or not np.isfinite(features.to_numpy(dtype=float)).all():
            raise ValueError("predictors must be finite numeric values")
        return features.to_numpy(dtype=np.float32), labels.to_numpy(dtype=np.int64), list(features.columns)

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "BreastCancerANN":
        """Create a stratified split, scale from training data, and train the ANN."""
        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        if x.ndim != 2 or x.shape[0] != y.size or x.shape[0] < 2:
            raise ValueError("features must be 2D and aligned with at least two labels")
        if not np.isfinite(x).all() or set(np.unique(y)) != {0, 1}:
            raise ValueError("features must be finite and labels must include classes 0 and 1")

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            shuffle=True,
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
                    Dense(32, activation="relu", kernel_initializer="he_uniform", input_shape=(x.shape[1],)),
                    Dense(32, activation="relu", kernel_initializer="he_uniform"),
                    Dense(1, activation="sigmoid", kernel_initializer="glorot_uniform"),
                ]
            )
            self.model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
            self.history = self.model.fit(
                x_train,
                y_train,
                batch_size=32,
                epochs=self.epochs,
                verbose=0,
            )
        else:
            self.model = MLPClassifier(
                hidden_layer_sizes=(32, 32),
                activation="relu",
                solver="adam",
                batch_size=32,
                max_iter=self.epochs,
                early_stopping=True,
                n_iter_no_change=15,
                random_state=self.random_state,
            )
            self.model.fit(x_train, y_train)
        return self

    def _probabilities(self, features: np.ndarray) -> np.ndarray:
        scaled = self.scaler.transform(np.asarray(features, dtype=np.float32))
        if Sequential is not None:
            # The sigmoid is trained on sklearn's 0=malignant, 1=benign label,
            # so its output is P(benign); expose P(malignant) consistently.
            return 1.0 - self.model.predict(scaled, verbose=0).reshape(-1)
        malignant_index = int(np.flatnonzero(self.model.classes_ == 0)[0])
        return self.model.predict_proba(scaled)[:, malignant_index]

    def evaluate(self) -> dict[str, object]:
        """Return held-out metrics with malignant (class 0) as the positive class."""
        if self.model is None:
            raise RuntimeError("call fit() before evaluate()")
        malignant_probability = self._probabilities(self._x_test)
        predictions = (malignant_probability < 0.5).astype(np.int64)  # output class is benign when P(malignant) < 0.5
        # Make the positive-class metrics explicit: malignant is encoded as 0.
        actual_malignant = (self._y_test == 0).astype(int)
        predicted_malignant = (predictions == 0).astype(int)
        return {
            "accuracy": float(accuracy_score(self._y_test, predictions)),
            "malignant_precision": float(precision_score(actual_malignant, predicted_malignant, zero_division=0)),
            "malignant_recall": float(recall_score(actual_malignant, predicted_malignant, zero_division=0)),
            "benign_specificity": float(recall_score(self._y_test, predictions, pos_label=1, zero_division=0)),
            "malignant_f1": float(f1_score(actual_malignant, predicted_malignant, zero_division=0)),
            "malignant_roc_auc": float(roc_auc_score(actual_malignant, malignant_probability)),
            "malignant_average_precision": float(average_precision_score(actual_malignant, malignant_probability)),
            "confusion_matrix": confusion_matrix(self._y_test, predictions, labels=[0, 1]),
            "classification_report": classification_report(
                self._y_test,
                predictions,
                labels=[0, 1],
                target_names=["malignant", "benign"],
                zero_division=0,
            ),
        }

    def predict(self, features: np.ndarray) -> pd.DataFrame:
        """Predict labels and malignant probability for new feature rows."""
        if self.model is None:
            raise RuntimeError("call fit() before predict()")
        x = np.asarray(features, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self.scaler.n_features_in_:
            raise ValueError(f"each input must contain {self.scaler.n_features_in_} features")
        probabilities = self._probabilities(x)
        labels = (probabilities < 0.5).astype(np.int64)
        return pd.DataFrame(
            {
                "prediction": labels,
                "label": np.where(labels == 0, "malignant", "benign"),
                "malignant_probability": probabilities,
            }
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to the assignment BreastCancer.csv")
    parser.add_argument("--epochs", type=int, default=150, help="ANN training epochs")
    args = parser.parse_args(argv)

    features, labels, feature_names = BreastCancerANN.load_data(args.csv)
    classifier = BreastCancerANN(epochs=args.epochs).fit(features, labels)
    results = classifier.evaluate()
    print(f"Dataset: {args.csv or 'scikit-learn Wisconsin diagnostic dataset'}")
    print(f"Samples: {len(labels)} | Features: {len(feature_names)} | Malignant rate: {(labels == 0).mean():.1%}")
    print(f"ANN: 2 hidden layers of 32 ReLU units | Backend: {classifier.backend}")
    print("\nHeld-out test metrics (malignant is the positive class):")
    for key, label in (
        ("accuracy", "Accuracy"),
        ("malignant_precision", "Malignant precision"),
        ("malignant_recall", "Malignant recall"),
        ("benign_specificity", "Benign specificity"),
        ("malignant_f1", "Malignant F1"),
        ("malignant_roc_auc", "Malignant ROC AUC"),
        ("malignant_average_precision", "Malignant average precision"),
    ):
        print(f"  {label}: {results[key]:.4f}")
    print("\nConfusion matrix (rows=true, columns=predicted; malignant, benign):")
    print(results["confusion_matrix"])
    print("\nClassification report:")
    print(results["classification_report"])
    print("\nExample prediction for the first sample:")
    print(classifier.predict(features[0]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
