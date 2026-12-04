"""Decision-tree classification example: predict whether a PokÃ©mon is legendary.

Run from this directory::

    python Decision_Tree_Quiz.py

The script reads ``Pokemon.csv`` beside itself by default. Use ``--csv`` for
another copy and ``--plot-tree`` to display a shallow, readable tree diagram.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree


class PokemonLegendaryDecisionTree:
    """Prepare PokÃ©mon features, train a decision tree, and report metrics."""

    TARGET = "Legendary"
    EXCLUDED_FEATURES = ("#", "Name")

    def __init__(
        self,
        test_size: float = 0.20,
        random_state: int = 42,
        max_depth: Optional[int] = 5,
    ) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        if max_depth is not None and max_depth < 1:
            raise ValueError("max_depth must be positive or None")
        self.test_size = test_size
        self.random_state = random_state
        self.max_depth = max_depth
        self.model: Optional[Pipeline] = None
        self.feature_names_: list[str] = []

    @classmethod
    def load_data(cls, csv_path: Optional[str | Path] = None) -> pd.DataFrame:
        """Load the PokÃ©mon CSV and check that its target is present."""
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'Pokemon.csv'
        if not path.is_file():
            raise FileNotFoundError(f"PokÃ©mon dataset not found: {path}")
        frame = pd.read_csv(path)
        if cls.TARGET not in frame:
            raise ValueError(f"CSV must include a {cls.TARGET!r} target column")
        if frame[cls.TARGET].isna().any():
            raise ValueError("Legendary target contains missing values")
        return frame

    @classmethod
    def prepare_data(cls, frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Select useful fields and convert Legendary values to binary labels."""
        if cls.TARGET not in frame:
            raise ValueError(f"DataFrame must include target column {cls.TARGET!r}")
        y_text = frame[cls.TARGET].astype(str).str.strip().str.casefold()
        labels = y_text.map({"false": 0, "true": 1, "no": 0, "yes": 1, "0": 0, "1": 1})
        if labels.isna().any() or labels.nunique() != 2:
            raise ValueError("Legendary must contain both boolean/binary classes")
        excluded = [column for column in cls.EXCLUDED_FEATURES if column in frame]
        features = frame.drop(columns=[cls.TARGET, *excluded]).copy()
        if features.empty:
            raise ValueError("No predictor columns remain after excluding target and identifiers")
        return features, labels.to_numpy(dtype=np.int64)

    def fit(self, features: pd.DataFrame, labels: Sequence[int]) -> "PokemonLegendaryDecisionTree":
        """Fit preprocessing and a cost-aware, depth-limited classification tree."""
        if not isinstance(features, pd.DataFrame) or features.empty:
            raise ValueError("features must be a non-empty pandas DataFrame")
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        if len(features) != len(y) or set(np.unique(y)) != {0, 1}:
            raise ValueError("features and binary labels must align and contain both classes")
        x_train, x_test, y_train, y_test = train_test_split(
            features, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        numeric = x_train.select_dtypes(include=[np.number]).columns.tolist()
        categorical = [column for column in x_train.columns if column not in numeric]
        transformers = []
        if numeric:
            transformers.append(("numeric", SimpleImputer(strategy="median"), numeric))
        if categorical:
            categorical_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ])
            transformers.append(("categorical", categorical_pipe, categorical))
        preprocessor = ColumnTransformer(transformers, remainder="drop")
        tree = DecisionTreeClassifier(
            criterion="gini",
            max_depth=self.max_depth,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=self.random_state,
        )
        self.model = Pipeline([("preprocessing", preprocessor), ("tree", tree)])
        self.model.fit(x_train, y_train)
        self._x_test, self._y_test = x_test, y_test
        self._train_size = len(y_train)
        self._numeric_columns, self._categorical_columns = numeric, categorical
        self.feature_names_ = self._get_transformed_feature_names()
        return self

    def _get_transformed_feature_names(self) -> list[str]:
        assert self.model is not None
        prep = self.model.named_steps["preprocessing"]
        names: list[str] = []
        if self._numeric_columns:
            names.extend(self._numeric_columns)
        if self._categorical_columns:
            encoder = prep.named_transformers_["categorical"].named_steps["onehot"]
            names.extend(encoder.get_feature_names_out(self._categorical_columns).tolist())
        return names

    def evaluate(self) -> dict[str, object]:
        """Calculate evaluation metrics on the held-out test partition."""
        if self.model is None or not hasattr(self, "_x_test"):
            raise RuntimeError("call fit() before evaluate()")
        predictions = self.model.predict(self._x_test)
        probabilities = self.model.predict_proba(self._x_test)[:, 1]
        return {
            "accuracy": accuracy_score(self._y_test, predictions),
            "balanced_accuracy": balanced_accuracy_score(self._y_test, predictions),
            "precision": precision_score(self._y_test, predictions, zero_division=0),
            "recall": recall_score(self._y_test, predictions, zero_division=0),
            "f1": f1_score(self._y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(self._y_test, probabilities),
            "average_precision": average_precision_score(self._y_test, probabilities),
            "confusion_matrix": confusion_matrix(self._y_test, predictions, labels=[0, 1]),
            "classification_report": classification_report(
                self._y_test, predictions, labels=[0, 1],
                target_names=["not legendary", "legendary"], zero_division=0,
            ),
        }

    def predict(self, pokemon: pd.DataFrame) -> np.ndarray:
        """Predict 0 (not legendary) or 1 (legendary) for feature rows."""
        if self.model is None:
            raise RuntimeError("call fit() before predict()")
        return self.model.predict(pokemon)

    def top_feature_importances(self, limit: int = 10) -> pd.Series:
        """Return the highest decision-tree feature importances."""
        if self.model is None:
            raise RuntimeError("call fit() before requesting feature importances")
        if limit < 1:
            raise ValueError("limit must be positive")
        importance = self.model.named_steps["tree"].feature_importances_
        return pd.Series(importance, index=self.feature_names_).sort_values(ascending=False).head(limit)

    def plot_tree(self, max_display_depth: Optional[int] = None) -> None:
        """Display the fitted tree, optionally showing only its top levels."""
        if self.model is None:
            raise RuntimeError("call fit() before plotting the tree")
        tree = self.model.named_steps["tree"]
        plt.figure(figsize=(20, 10))
        plot_tree(
            tree,
            feature_names=self.feature_names_,
            class_names=["not legendary", "legendary"],
            filled=True,
            rounded=True,
            max_depth=max_display_depth,
            fontsize=8,
        )
        plt.tight_layout()
        plt.show()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to Pokemon.csv")
    parser.add_argument("--plot-tree", action="store_true", help="display a visualization of the fitted tree")
    parser.add_argument("--max-depth", type=int, default=5, help="maximum fitted tree depth (default: 5)")
    args = parser.parse_args(argv)

    data = PokemonLegendaryDecisionTree.load_data(args.csv)
    features, labels = PokemonLegendaryDecisionTree.prepare_data(data)
    classifier = PokemonLegendaryDecisionTree(max_depth=args.max_depth).fit(features, labels)
    metrics = classifier.evaluate()
    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'Pokemon.csv'}")
    print(f"PokÃ©mon: {len(data):,} | Predictors: {features.shape[1]} | Legendary: {labels.sum():,} ({labels.mean():.1%})")
    print(f"Train rows: {classifier._train_size:,} | Test rows: {len(classifier._y_test):,} | Tree depth: {classifier.model.named_steps['tree'].get_depth()}")
    print("Metrics (positive class: legendary):")
    for key in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
        print(f"  {key.replace('_', ' ').title()}: {metrics[key]:.4f}")
    print("Confusion matrix (rows=true, columns=predicted; not legendary, legendary):")
    print(metrics["confusion_matrix"])
    print("Classification report:")
    print(metrics["classification_report"])
    print("Top feature importances:")
    print(classifier.top_feature_importances().to_string())
    if args.plot_tree:
        classifier.plot_tree()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
