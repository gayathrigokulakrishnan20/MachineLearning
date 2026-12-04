"""Train two diabetes classifiers from the assignment dataset.

Run from this directory::

    python AI_Assignment_Diabetes_Detection.py

The script reads ``diabetes.csv`` beside itself. The first model uses
Pregnancies, Glucose, and BloodPressure with one 8-unit hidden layer and SGD.
The second uses every predictor with three 16-unit hidden layers and Adam.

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


class DiabetesClassifier:
    """Neural network classifier for the Pima diabetes dataset."""

    REQUIRED_COLUMNS = (
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
    )
    BASIC_FEATURES = ("Pregnancies", "Glucose", "BloodPressure")

    def __init__(self, test_size: float = 0.25, random_state: int = 10) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        self.test_size = test_size
        self.random_state = random_state
        self.models: dict[str, MLPClassifier] = {}
        self.scalers: dict[str, StandardScaler] = {}
        self._test_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @classmethod
    def load_data(cls, csv_path: Optional[str | Path] = None) -> pd.DataFrame:
        """Load and validate the assignment CSV."""
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'diabetes.csv'
        if not path.is_file():
            raise FileNotFoundError(f"Diabetes CSV not found: {path}")
        frame = pd.read_csv(path)
        missing = sorted(set(cls.REQUIRED_COLUMNS) - set(frame.columns))
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
        for column in cls.REQUIRED_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not set(frame["Outcome"].unique()).issubset({0, 1}):
            raise ValueError("Outcome must be encoded as 0 (no diabetes) or 1 (diabetes)")
        return frame

    def _train_model(
        self,
        name: str,
        features: np.ndarray,
        labels: np.ndarray,
        hidden_layers: tuple[int, ...],
        optimizer: str,
        epochs: int,
    ) -> None:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=self.test_size,
            random_state=self.random_state,
            shuffle=True,
            stratify=labels,
        )
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)
        model = MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            activation="relu",
            solver=optimizer,
            batch_size=10,
            max_iter=epochs,
            random_state=self.random_state,
            learning_rate_init=0.01 if optimizer == "sgd" else 0.001,
        )
        model.fit(x_train, y_train)
        self.models[name] = model
        self.scalers[name] = scaler
        self._test_data[name] = (x_test, y_test)

    def fit(self, data: pd.DataFrame) -> "DiabetesClassifier":
        """Fit both assignment models using separate stratified test splits."""
        labels = data["Outcome"].to_numpy(dtype=np.int64)
        if np.unique(labels).size != 2:
            raise ValueError("Outcome must contain both classes")
        basic_features = data.loc[:, self.BASIC_FEATURES].to_numpy(dtype=np.float64)
        all_features = data.drop(columns="Outcome").to_numpy(dtype=np.float64)
        if not np.isfinite(basic_features).all() or not np.isfinite(all_features).all():
            raise ValueError("features must contain only finite numeric values")

        self._train_model("basic", basic_features, labels, (8,), "sgd", 100)
        self._train_model("all_features", all_features, labels, (16, 16, 16), "adam", 150)
        return self

    def evaluate(self, model_name: str) -> dict[str, object]:
        """Return held-out accuracy, F1, confusion matrix, and class report."""
        if model_name not in self.models:
            raise ValueError("model_name must be 'basic' or 'all_features' after fit()")
        x_test, y_test = self._test_data[model_name]
        predictions = self.models[model_name].predict(x_test)
        return {
            "accuracy": accuracy_score(y_test, predictions),
            "f1": f1_score(y_test, predictions),
            "confusion_matrix": confusion_matrix(y_test, predictions),
            "classification_report": classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                target_names=["no diabetes", "diabetes"],
                zero_division=0,
            ),
        }

    def predict(self, features: np.ndarray, model_name: str = "all_features") -> np.ndarray:
        """Predict class labels with a fitted model (1 means diabetes)."""
        if model_name not in self.models:
            raise ValueError("model_name must be a fitted model: 'basic' or 'all_features'")
        x = np.asarray(features, dtype=np.float64)
        expected = 3 if model_name == "basic" else len(self.REQUIRED_COLUMNS) - 1
        if x.ndim != 2 or x.shape[1] != expected:
            raise ValueError(f"{model_name} model expects {expected} feature columns")
        return self.models[model_name].predict(self.scalers[model_name].transform(x))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to diabetes.csv")
    args = parser.parse_args(argv)

    data = DiabetesClassifier.load_data(args.csv)
    classifier = DiabetesClassifier().fit(data)
    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'diabetes.csv'}")
    print(f"Patients: {len(data)} | Diabetes rate: {data['Outcome'].mean():.1%}")
    for name, title in (("basic", "Three-feature SGD model"), ("all_features", "All-feature Adam model")):
        result = classifier.evaluate(name)
        print(f"\n{title}")
        print(f"Accuracy: {result['accuracy']:.4f} | F1 score: {result['f1']:.4f}")
        print("Confusion matrix (rows=true, columns=predicted; no diabetes, diabetes):")
        print(result["confusion_matrix"])
        print(result["classification_report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
