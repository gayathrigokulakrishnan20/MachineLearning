"""Predict customer churn with a scaled neural network.

Run from this directory::

    python AI_Assignment_Customer_Churn.py

The default input is the assignment's ``customer_churn.csv`` beside this
script. Pass ``--csv PATH`` to use another copy of the same Telco dataset.

Dependencies: pandas, NumPy, and scikit-learn.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


class CustomerChurnClassifier:
    """Train and evaluate a neural network on customer billing features."""

    FEATURES = ("tenure", "MonthlyCharges", "TotalCharges")

    def __init__(self, test_size: float = 0.25, random_state: int = 42) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = MLPClassifier(
            hidden_layer_sizes=(8,),
            activation="relu",
            solver="adam",
            batch_size=32,
            max_iter=300,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=random_state,
        )

    @classmethod
    def load_data(cls, csv_path: Optional[str | Path] = None) -> tuple[pd.DataFrame, np.ndarray]:
        """Load and validate the CSV, encoding Yes/No as 1/0."""
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'customer_churn.csv'
        if not path.is_file():
            raise FileNotFoundError(f"Customer churn CSV not found: {path}")
        frame = pd.read_csv(path)
        required = {*cls.FEATURES, "Churn"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

        features = frame.loc[:, cls.FEATURES].apply(pd.to_numeric, errors="coerce")
        # Empty TotalCharges values occur for new accounts with zero tenure.
        features = features.fillna(0.0)
        churn = frame["Churn"].astype(str).str.strip().str.lower().map({"no": 0, "yes": 1})
        if churn.isna().any():
            raise ValueError("Churn column must contain only 'Yes' or 'No'")
        return features, churn.to_numpy(dtype=np.int64)

    def fit(self, features: pd.DataFrame | np.ndarray, labels: np.ndarray) -> "CustomerChurnClassifier":
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        if x.ndim != 2 or x.shape[0] != y.size or x.shape[0] < 2:
            raise ValueError("features must be 2D and aligned with at least two labels")
        if x.shape[1] != len(self.FEATURES):
            raise ValueError(f"expected {len(self.FEATURES)} features: {', '.join(self.FEATURES)}")
        if not np.isfinite(x).all():
            raise ValueError("features must contain only finite numeric values")
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("labels must contain both classes encoded as 0 and 1")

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
        self.model.fit(x_train, y_train)
        return self

    def evaluate(self) -> dict[str, object]:
        """Return metrics for the held-out test split created during fit()."""
        if not hasattr(self, "_x_test"):
            raise RuntimeError("call fit() before evaluate()")
        predictions = self.model.predict(self._x_test)
        return {
            "accuracy": accuracy_score(self._y_test, predictions),
            "f1": f1_score(self._y_test, predictions),
            "confusion_matrix": confusion_matrix(self._y_test, predictions),
            "classification_report": classification_report(
                self._y_test,
                predictions,
                labels=[0, 1],
                target_names=["no churn", "churn"],
                zero_division=0,
            ),
        }

    def predict(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict churn labels: 0 means retained, 1 means churned."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.FEATURES):
            raise ValueError(f"features must have {len(self.FEATURES)} columns")
        return self.model.predict(self.scaler.transform(x))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to a customer churn CSV")
    args = parser.parse_args(argv)

    features, labels = CustomerChurnClassifier.load_data(args.csv)
    classifier = CustomerChurnClassifier().fit(features, labels)
    result = classifier.evaluate()

    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'customer_churn.csv'}")
    print(f"Customers: {len(labels)} | Churn rate: {labels.mean():.1%}")
    print(f"Features: {', '.join(CustomerChurnClassifier.FEATURES)}")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"Churn F1 score: {result['f1']:.4f}")
    print("Confusion matrix (rows=true, columns=predicted; no churn, churn):")
    print(result["confusion_matrix"])
    print("Classification report:")
    print(result["classification_report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
