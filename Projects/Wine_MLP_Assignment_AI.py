"""Wine cultivar classification with a scaled multilayer perceptron (MLP).

The notebook's wine.csv workflow labels the first column as a class ID, but then
uses Alcohol as a continuous target with a sigmoid output and reports an
"accuracy" metric. This is a classification assignment, so this implementation
uses the cultivar/class as the target and all 13 chemical measurements as input.
The same UCI wine data is loaded from scikit-learn, so a separate CSV is not
required. The scaler is fitted only on the training split via a Pipeline.

Requirements: numpy, scikit-learn
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from sklearn.datasets import load_wine
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class WineMLPClassifier:
    """Train and evaluate an MLP to identify wine cultivar from chemistry.

    The network uses two ReLU hidden layers (6 and 4 units), corresponding to
    the layer sizes in the notebook. A three-class softmax output is handled by
    scikit-learn's ``MLPClassifier``.
    """

    def __init__(self, test_size: float = 0.25, random_state: int = 10,
                 hidden_layer_sizes: tuple[int, ...] = (6, 4),
                 max_iter: int = 1500) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        self.test_size = test_size
        self.random_state = random_state
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.feature_names: Optional[list[str]] = None
        self.class_names: Optional[list[str]] = None
        self.X_train: Optional[np.ndarray] = None
        self.X_test: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=hidden_layer_sizes,
                activation="relu",
                solver="adam",
                batch_size=32,
                max_iter=max_iter,
                early_stopping=False,
                learning_rate_init=0.005,
                tol=1e-5,
                n_iter_no_change=100,
                random_state=random_state,
            )),
        ])

    @staticmethod
    def load_data() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
        """Load the built-in Wine Recognition dataset (178 rows, 13 features)."""
        dataset = load_wine()
        return dataset.data, dataset.target, list(dataset.feature_names), list(dataset.target_names)

    def fit(self) -> "WineMLPClassifier":
        """Load the data, make a stratified holdout split, and fit the pipeline."""
        X, y, self.feature_names, self.class_names = self.load_data()
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )
        self.model.fit(self.X_train, self.y_train)
        return self

    def predict(self, features: Any) -> np.ndarray:
        """Predict cultivar class IDs for one row or a batch of 13 feature rows."""
        return self.model.predict(np.asarray(features, dtype=float))

    def evaluate(self) -> Dict[str, Any]:
        """Return standard multiclass classification metrics on the holdout set."""
        if self.X_test is None or self.y_test is None or self.class_names is None:
            raise RuntimeError("Call fit() before evaluate().")
        predicted = self.model.predict(self.X_test)
        labels = np.arange(len(self.class_names))
        return {
            "accuracy": accuracy_score(self.y_test, predicted),
            "macro_precision": precision_score(self.y_test, predicted, average="macro", zero_division=0),
            "macro_recall": recall_score(self.y_test, predicted, average="macro", zero_division=0),
            "macro_f1": f1_score(self.y_test, predicted, average="macro", zero_division=0),
            "weighted_f1": f1_score(self.y_test, predicted, average="weighted", zero_division=0),
            "confusion_matrix": confusion_matrix(self.y_test, predicted, labels=labels),
            "classification_report": classification_report(
                self.y_test, predicted, labels=labels, target_names=self.class_names,
                zero_division=0,
            ),
            "predictions": predicted,
        }

    def get_weights_and_biases(self) -> list[Dict[str, np.ndarray]]:
        """Return learned matrices and bias vectors for each dense network layer."""
        mlp = self.model.named_steps["mlp"]
        return [
            {"layer": index + 1, "weights": weights.copy(), "biases": biases.copy()}
            for index, (weights, biases) in enumerate(zip(mlp.coefs_, mlp.intercepts_))
        ]


def main() -> None:
    """Train the example and print the metrics and learned parameter shapes."""
    example = WineMLPClassifier().fit()
    X, y, feature_names, class_names = example.load_data()
    result = example.evaluate()

    print("Wine cultivar classification with an MLP")
    print(f"Dataset: {len(y)} samples, {len(feature_names)} features, {len(class_names)} classes")
    print(f"Train/test rows: {len(example.y_train)}/{len(example.y_test)}")
    print(f"Hidden layers: {example.hidden_layer_sizes}; iterations: {example.model.named_steps['mlp'].n_iter_}")
    print("\nMetrics:")
    for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
        print(f"  {metric}: {result[metric]:.4f}")
    print("\nConfusion matrix (rows=true class, columns=predicted class):")
    print(result["confusion_matrix"])
    print("\nClassification report:")
    print(result["classification_report"])
    print("Learned layer parameter shapes:")
    for layer in example.get_weights_and_biases():
        print(f"  Layer {layer['layer']}: weights {layer['weights'].shape}, biases {layer['biases'].shape}")


if __name__ == "__main__":
    main()
