"""Classify breast tumors as malignant or benign with a neural network.

Run with the included scikit-learn dataset::

    python AI_Assignment_Breast_Cancer_Prediction.py

Or provide the assignment CSV (with a ``diagnosis`` column)::

    python AI_Assignment_Breast_Cancer_Prediction.py --csv BreastCancer.csv

Dependencies: NumPy and scikit-learn. Pandas is needed only for CSV input.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


class BreastCancerClassifier:
    """Scaled two-layer neural network for breast cancer diagnosis."""

    def __init__(self, test_size: float = 0.2, random_state: int = 42) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = MLPClassifier(
            hidden_layer_sizes=(32, 32),
            activation="relu",
            solver="adam",
            batch_size=32,
            max_iter=150,
            random_state=random_state,
            early_stopping=True,
            n_iter_no_change=15,
        )
        self.feature_names: Optional[list[str]] = None
        self.classes_: Optional[np.ndarray] = None

    @staticmethod
    def load_data(csv_path: Optional[str | Path] = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Load the assignment CSV or sklearn's bundled diagnostic dataset."""
        if csv_path is None:
            dataset = load_breast_cancer()
            # sklearn labels malignant as 0 and benign as 1; keep that meaning.
            return dataset.data, dataset.target, list(dataset.feature_names)

        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("CSV input requires pandas; install it or omit --csv") from exc

        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"CSV file not found: {path}")
        frame = pd.read_csv(path)
        if "diagnosis" not in frame.columns:
            raise ValueError("CSV must include a 'diagnosis' column")
        labels = frame["diagnosis"].astype(str).str.strip().str.upper()
        mapping = {"M": 0, "B": 1, "MALIGNANT": 0, "BENIGN": 1}
        unknown = sorted(set(labels) - set(mapping))
        if unknown:
            raise ValueError(f"unrecognized diagnosis labels: {unknown}")
        drop_columns = [name for name in ("diagnosis", "id", "Unnamed: 32") if name in frame.columns]
        features = frame.drop(columns=drop_columns).apply(lambda column: __import__("pandas").to_numeric(column, errors="raise"))
        return features.to_numpy(dtype=np.float64), labels.map(mapping).to_numpy(dtype=np.int64), list(features.columns)

    def fit(self, features: np.ndarray, labels: np.ndarray, feature_names: Optional[list[str]] = None) -> "BreastCancerClassifier":
        features = np.asarray(features, dtype=np.float64)
        labels = np.asarray(labels).reshape(-1)
        if features.ndim != 2 or features.shape[0] != labels.size or features.shape[0] < 2:
            raise ValueError("features must be a 2D array aligned with at least two labels")
        if not np.isfinite(features).all():
            raise ValueError("features must contain only finite values")
        if np.unique(labels).size != 2:
            raise ValueError("labels must contain exactly two classes")

        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=self.test_size,
            random_state=self.random_state,
            shuffle=True,
            stratify=labels,
        )
        x_train = self.scaler.fit_transform(x_train)
        x_test = self.scaler.transform(x_test)
        self.model.fit(x_train, y_train)
        self.feature_names = feature_names
        self.classes_ = np.unique(labels)
        self._x_test = x_test
        self._y_test = y_test
        return self

    def evaluate(self) -> dict[str, object]:
        """Evaluate against the held-out split created by fit()."""
        if not hasattr(self, "_x_test"):
            raise RuntimeError("call fit() before evaluate()")
        predictions = self.model.predict(self._x_test)
        return {
            "accuracy": accuracy_score(self._y_test, predictions),
            "f1": f1_score(self._y_test, predictions, pos_label=0),
            "confusion_matrix": confusion_matrix(self._y_test, predictions),
            "classification_report": classification_report(
                self._y_test,
                predictions,
                labels=[0, 1],
                target_names=["malignant", "benign"],
                zero_division=0,
            ),
        }

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict class labels (0 = malignant, 1 = benign)."""
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("features must be a 2D array")
        return self.model.predict(self.scaler.transform(values))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="optional CSV with diagnosis and feature columns")
    args = parser.parse_args(argv)

    features, labels, names = BreastCancerClassifier.load_data(args.csv)
    classifier = BreastCancerClassifier().fit(features, labels, names)
    results = classifier.evaluate()

    print(f"Dataset: {'CSV ' + args.csv if args.csv else 'scikit-learn breast cancer dataset'}")
    print(f"Samples: {len(labels)} | Features: {len(names)}")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Malignant F1 score: {results['f1']:.4f}")
    print("Confusion matrix (rows=true, columns=predicted; malignant, benign):")
    print(results["confusion_matrix"])
    print("Classification report:")
    print(results["classification_report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
