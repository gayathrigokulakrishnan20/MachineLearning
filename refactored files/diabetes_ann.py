"""Two diabetes ANN examples based on the source Keras assignment.

The source notebook specifies (1) one hidden layer with 8 nodes, SGD, 100
epochs, and three predictors, and (2) three hidden layers with 16 nodes each,
Adam, 150 epochs, and all predictors. This equivalent scikit-learn MLP version
runs in environments without TensorFlow while keeping those architectures and
training settings. Dataset: ``diabetes.csv`` beside this script by default.

Run::

    python Diabetes_ANN_Keras_Models.py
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
from sklearn.preprocessing import StandardScaler


class DiabetesANNComparison:
    """Train and compare both neural-network architectures from the notebook."""

    TARGET = "Outcome"
    THREE_FEATURES = ("Pregnancies", "Glucose", "BloodPressure")

    def __init__(self, test_size: float = 0.20, random_state: int = 42) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        self.test_size = test_size
        self.random_state = random_state
        self.models: dict[str, Pipeline] = {}

    @classmethod
    def load_data(cls, csv_path: Optional[str | Path] = None) -> pd.DataFrame:
        """Load and validate the Pima diabetes CSV."""
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'diabetes.csv'
        if not path.is_file():
            raise FileNotFoundError(f"Diabetes dataset not found: {path}")
        frame = pd.read_csv(path)
        required = {*cls.THREE_FEATURES, cls.TARGET}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
        return frame

    @classmethod
    def prepare_data(cls, frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """Return all eight predictors, binary labels, and the three-feature view."""
        if cls.TARGET not in frame:
            raise ValueError(f"DataFrame must include {cls.TARGET!r}")
        all_features = frame.drop(columns=[cls.TARGET]).apply(pd.to_numeric, errors="coerce")
        if all_features.isna().any().any() or not np.isfinite(all_features.to_numpy(dtype=float)).all():
            raise ValueError("Predictor values must be finite numeric values")
        labels = pd.to_numeric(frame[cls.TARGET], errors="coerce")
        if labels.isna().any() or set(labels.unique()) != {0, 1}:
            raise ValueError("Outcome must contain both binary labels 0 and 1")
        return all_features, labels.to_numpy(dtype=np.int64), all_features.loc[:, cls.THREE_FEATURES]

    @staticmethod
    def _make_model(hidden_layers: tuple[int, ...], solver: str, epochs: int, seed: int) -> Pipeline:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("neural_network", MLPClassifier(
                hidden_layer_sizes=hidden_layers,
                activation="relu",
                solver=solver,
                batch_size=10,
                learning_rate_init=0.01 if solver == "sgd" else 0.001,
                momentum=0.9,
                max_iter=epochs,
                tol=0.0,
                n_iter_no_change=epochs + 1,
                random_state=seed,
            )),
        ])

    def fit(self, all_features: pd.DataFrame, labels: Sequence[int]) -> "DiabetesANNComparison":
        """Use one stratified split and train both assignment models."""
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        if not isinstance(all_features, pd.DataFrame) or len(all_features) != y.size:
            raise ValueError("all_features must be a DataFrame aligned with labels")
        if not set(np.unique(y)) == {0, 1}:
            raise ValueError("labels must contain both classes 0 and 1")
        if not set(self.THREE_FEATURES).issubset(all_features.columns):
            raise ValueError(f"all_features must include: {', '.join(self.THREE_FEATURES)}")
        x_train, x_test, y_train, y_test = train_test_split(
            all_features, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        self._x_train_three = x_train.loc[:, self.THREE_FEATURES]
        self._x_test_three = x_test.loc[:, self.THREE_FEATURES]
        self._x_train_all, self._x_test_all = x_train, x_test
        self._y_test, self._y_train = y_test, y_train
        self.models = {
            "three_feature_sgd": self._make_model((8,), "sgd", 100, self.random_state),
            "all_feature_adam": self._make_model((16, 16, 16), "adam", 150, self.random_state),
        }
        self.models["three_feature_sgd"].fit(self._x_train_three, y_train)
        self.models["all_feature_adam"].fit(self._x_train_all, y_train)
        return self

    def evaluate(self, model_name: str) -> dict[str, object]:
        """Return held-out binary metrics for the selected model."""
        if model_name not in self.models:
            raise ValueError(f"unknown model {model_name!r}; choose one of {', '.join(self.models)}")
        model = self.models[model_name]
        x_test = self._x_test_three if model_name == "three_feature_sgd" else self._x_test_all
        prediction = model.predict(x_test)
        probability = model.predict_proba(x_test)[:, 1]
        return {
            "accuracy": accuracy_score(self._y_test, prediction),
            "precision": precision_score(self._y_test, prediction, zero_division=0),
            "recall": recall_score(self._y_test, prediction, zero_division=0),
            "f1": f1_score(self._y_test, prediction, zero_division=0),
            "roc_auc": roc_auc_score(self._y_test, probability),
            "average_precision": average_precision_score(self._y_test, probability),
            "confusion_matrix": confusion_matrix(self._y_test, prediction, labels=[0, 1]),
            "classification_report": classification_report(
                self._y_test, prediction, labels=[0, 1],
                target_names=["no diabetes", "diabetes"], zero_division=0,
            ),
        }

    def predict(self, model_name: str, features: pd.DataFrame) -> np.ndarray:
        """Predict diabetes labels with the matching feature set."""
        if model_name not in self.models:
            raise ValueError(f"unknown model {model_name!r}; choose one of {', '.join(self.models)}")
        expected = self.THREE_FEATURES if model_name == "three_feature_sgd" else tuple(self._x_train_all.columns)
        missing = [name for name in expected if name not in features]
        if missing:
            raise ValueError(f"missing predictor columns: {', '.join(missing)}")
        return self.models[model_name].predict(features.loc[:, expected])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to diabetes.csv")
    args = parser.parse_args(argv)
    data = DiabetesANNComparison.load_data(args.csv)
    all_features, labels, _ = DiabetesANNComparison.prepare_data(data)
    comparison = DiabetesANNComparison().fit(all_features, labels)
    model_descriptions = {
        "three_feature_sgd": "Model A: 3 features | hidden layers (8,) | SGD | 100 epochs | batch size 10",
        "all_feature_adam": "Model B: 8 features | hidden layers (16, 16, 16) | Adam | 150 epochs | batch size 10",
    }
    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'diabetes.csv'}")
    print(f"Patients: {len(data):,} | Positive outcomes: {labels.sum():,} ({labels.mean():.1%})")
    print(f"Train rows: {len(comparison._y_train):,} | Test rows: {len(comparison._y_test):,}")
    for name, description in model_descriptions.items():
        metrics = comparison.evaluate(name)
        fitted = comparison.models[name].named_steps["neural_network"]
        print(f"\n{description} (iterations completed: {fitted.n_iter_})")
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
            print(f"  {key.replace('_', ' ').title()}: {metrics[key]:.4f}")
        print("  Confusion matrix (rows=true, columns=predicted; no diabetes, diabetes):")
        print(metrics["confusion_matrix"])
        print("  Classification report:")
        print(metrics["classification_report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
