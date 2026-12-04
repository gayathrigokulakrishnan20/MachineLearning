"""Diabetes prediction with a tuned, interpretable decision tree.

Run from this directory::

    python Assignment_decisionTree.py

Use ``--csv PATH`` for another copy of the Pima diabetes CSV, or ``--plot`` to
save a diagram of the fitted tree as ``diabetes_decision_tree.png``.

The target is Outcome (0 = no diabetes, 1 = diabetes). The model is an
educational demonstration and is not intended for clinical decisions.

Dependencies: pandas, NumPy, and scikit-learn. Matplotlib is needed for --plot.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


class DiabetesDecisionTree:
    """Train, tune, evaluate, and explain a diabetes decision tree."""

    TARGET = "Outcome"
    ZERO_MEANS_MISSING = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")

    def __init__(self, test_size: float = 0.25, random_state: int = 42, cv_folds: int = 5) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        if cv_folds < 2:
            raise ValueError("cv_folds must be at least 2")
        self.test_size = test_size
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.search: Optional[GridSearchCV] = None
        self.feature_names: list[str] = []

    @classmethod
    def load_data(cls, csv_path: Optional[str | Path] = None) -> tuple[pd.DataFrame, pd.Series]:
        """Load and validate the Pima diabetes dataset."""
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'diabetes.csv'
        if not path.is_file():
            raise FileNotFoundError(f"Diabetes CSV not found: {path}")
        frame = pd.read_csv(path)
        if cls.TARGET not in frame.columns:
            raise ValueError(f"CSV must include a '{cls.TARGET}' target column")
        y = pd.to_numeric(frame[cls.TARGET], errors="raise").astype(int)
        X = frame.drop(columns=[cls.TARGET]).apply(pd.to_numeric, errors="raise")
        if X.empty or X.shape[1] < 1:
            raise ValueError("CSV must contain at least one predictor column")
        if not set(y.unique()).issubset({0, 1}) or y.nunique() != 2:
            raise ValueError("Outcome must contain both classes, encoded as 0 and 1")
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("predictors must contain only finite numbers")
        # In this dataset, a zero measurement for these fields represents an
        # unrecorded value. Imputation is fitted inside each CV fold below.
        for column in cls.ZERO_MEANS_MISSING:
            if column in X.columns:
                X.loc[X[column] == 0, column] = np.nan
        return X, y

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "DiabetesDecisionTree":
        """Tune tree depth and leaf size using training data only."""
        X = features.copy()
        y = pd.Series(target).astype(int)
        if len(X) != len(y) or len(X) < self.cv_folds * 2:
            raise ValueError("features and target must align and contain enough rows for CV")
        if y.nunique() != 2:
            raise ValueError("target must contain both outcome classes")
        self.feature_names = list(X.columns)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "tree",
                    DecisionTreeClassifier(random_state=self.random_state),
                ),
            ]
        )
        parameter_grid = {
            "tree__criterion": ["gini", "entropy"],
            "tree__max_depth": [2, 3, 4, 5, 6, None],
            "tree__min_samples_leaf": [1, 2, 5, 10],
            "tree__class_weight": [None, "balanced"],
        }
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        self.search = GridSearchCV(
            pipeline,
            parameter_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            refit=True,
            return_train_score=True,
        )
        self.search.fit(X_train, y_train)
        self._X_test = X_test
        self._y_test = y_test
        self._X_train = X_train
        self._y_train = y_train
        self._cv_best_score = float(self.search.best_score_)
        return self

    @property
    def model(self) -> Pipeline:
        if self.search is None:
            raise RuntimeError("call fit() before accessing the model")
        return self.search.best_estimator_

    def evaluate(self) -> dict[str, object]:
        """Evaluate the selected model once on its held-out test set."""
        if self.search is None:
            raise RuntimeError("call fit() before evaluate()")
        predictions = self.model.predict(self._X_test)
        probabilities = self.model.predict_proba(self._X_test)[:, 1]
        return {
            "accuracy": float(accuracy_score(self._y_test, predictions)),
            "precision": float(precision_score(self._y_test, predictions, zero_division=0)),
            "recall": float(recall_score(self._y_test, predictions, zero_division=0)),
            "specificity": float(recall_score(self._y_test, predictions, pos_label=0, zero_division=0)),
            "f1": float(f1_score(self._y_test, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(self._y_test, probabilities)),
            "average_precision": float(average_precision_score(self._y_test, probabilities)),
            "confusion_matrix": confusion_matrix(self._y_test, predictions, labels=[0, 1]),
            "classification_report": classification_report(
                self._y_test,
                predictions,
                labels=[0, 1],
                target_names=["no diabetes", "diabetes"],
                zero_division=0,
            ),
        }

    def feature_importances(self) -> pd.DataFrame:
        """Return fitted tree feature importances from highest to lowest."""
        tree = self.model.named_steps["tree"]
        return pd.DataFrame(
            {"feature": self.feature_names, "importance": tree.feature_importances_}
        ).sort_values("importance", ascending=False, ignore_index=True)

    def predict_one(self, patient: dict[str, float]) -> dict[str, object]:
        """Predict one patient and return the decision rules used by the tree."""
        if self.search is None:
            raise RuntimeError("call fit() before predict_one()")
        missing = sorted(set(self.feature_names) - set(patient))
        if missing:
            raise ValueError(f"patient is missing features: {', '.join(missing)}")
        row = pd.DataFrame([{name: patient[name] for name in self.feature_names}])
        for column in self.ZERO_MEANS_MISSING:
            if column in row.columns and row.at[0, column] == 0:
                row.at[0, column] = np.nan
        transformed = self.model.named_steps["imputer"].transform(row)
        tree = self.model.named_steps["tree"]
        prediction = int(tree.predict(transformed)[0])
        probability = float(tree.predict_proba(transformed)[0, 1])
        path = tree.decision_path(transformed).indices
        rules = []
        for node in path[:-1]:
            feature_index = tree.tree_.feature[node]
            if feature_index < 0:
                continue
            name = self.feature_names[feature_index]
            threshold = tree.tree_.threshold[node]
            went_left = transformed[0, feature_index] <= threshold
            relation = "<=" if went_left else ">"
            rules.append(f"{name} {relation} {threshold:.3f}" if went_left else f"{name} {relation} {threshold:.3f}")
        return {
            "prediction": prediction,
            "label": "diabetes" if prediction == 1 else "no diabetes",
            "diabetes_probability": probability,
            "rules": rules,
        }

    def save_tree_plot(self, output_path: str | Path) -> Path:
        """Render the selected tree; requires matplotlib."""
        try:
            import matplotlib.pyplot as plt
            from sklearn.tree import plot_tree
        except ImportError as exc:
            raise RuntimeError("tree plotting requires matplotlib") from exc
        path = Path(output_path)
        fig, ax = plt.subplots(figsize=(22, 12))
        plot_tree(
            self.model.named_steps["tree"],
            feature_names=self.feature_names,
            class_names=["no diabetes", "diabetes"],
            filled=True,
            rounded=True,
            proportion=True,
            impurity=False,
            ax=ax,
        )
        fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to a Pima diabetes CSV")
    parser.add_argument("--plot", action="store_true", help="save the fitted tree diagram")
    parser.add_argument("--cv-folds", type=int, default=5, help="stratified tuning folds")
    args = parser.parse_args(argv)

    features, target = DiabetesDecisionTree.load_data(args.csv)
    classifier = DiabetesDecisionTree(cv_folds=args.cv_folds).fit(features, target)
    results = classifier.evaluate()

    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'diabetes.csv'}")
    print(f"Patients: {len(target)} | Predictors: {features.shape[1]} | Diabetes prevalence: {target.mean():.1%}")
    print(f"Training rows: {len(classifier._X_train)} | Test rows: {len(classifier._X_test)}")
    print(f"Best cross-validation ROC AUC: {classifier._cv_best_score:.4f}")
    print(f"Selected settings: {classifier.search.best_params_}")
    print("\nHeld-out test metrics:")
    for metric in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "average_precision"):
        print(f"  {metric.replace('_', ' ').title()}: {results[metric]:.4f}")
    print("\nConfusion matrix (rows=true, columns=predicted; no diabetes, diabetes):")
    print(results["confusion_matrix"])
    print("\nClassification report:")
    print(results["classification_report"])
    print("Top feature importances:")
    print(classifier.feature_importances().head(8).to_string(index=False))

    example = features.iloc[0].fillna(features.median()).to_dict()
    example_result = classifier.predict_one(example)
    print("\nExample prediction for the first dataset row:")
    print(f"  Result: {example_result['label']}")
    print(f"  Model diabetes probability: {example_result['diabetes_probability']:.1%}")
    print("  Decision path: " + " -> ".join(example_result["rules"]))
    if args.plot:
        plot_path = classifier.save_tree_plot(Path(__file__).with_name("diabetes_decision_tree.png"))
        print(f"\nTree diagram saved to: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
