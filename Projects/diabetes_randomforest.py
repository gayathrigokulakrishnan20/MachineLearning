"""Predict diabetes with a tuned random forest on the Pima dataset.

Run from this directory::

    python Assignment_RandomForest.py

Use ``--csv PATH`` for another diabetes CSV, ``--probability`` for a new
patient's predictor values, or ``--plot`` to save confusion-matrix, ROC, and
feature-importance plots.

Outcome is 0 (no diabetes) or 1 (diabetes). This is an educational example,
not a clinical tool.

Dependencies: pandas, NumPy, and scikit-learn. Matplotlib is needed for --plot.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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


class DiabetesRandomForest:
    """Train, tune, evaluate, and use a random forest diabetes model."""

    TARGET = "Outcome"
    ZERO_MEANS_MISSING = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")

    def __init__(self, test_size: float = 0.30, random_state: int = 1, cv_folds: int = 3) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        if cv_folds < 2:
            raise ValueError("cv_folds must be at least 2")
        self.test_size = test_size
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.search: Optional[GridSearchCV] = None

    @classmethod
    def load_data(cls, csv_path: Optional[str | Path] = None) -> tuple[pd.DataFrame, pd.Series]:
        """Load and validate the Pima diabetes data."""
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'diabetes.csv'
        if not path.is_file():
            raise FileNotFoundError(f"Diabetes CSV not found: {path}")
        frame = pd.read_csv(path)
        if cls.TARGET not in frame.columns:
            raise ValueError(f"CSV must include an '{cls.TARGET}' target column")
        features = frame.drop(columns=[cls.TARGET]).apply(pd.to_numeric, errors="raise")
        target = pd.to_numeric(frame[cls.TARGET], errors="raise").astype(int)
        if len(features) < 5 or len(features) != len(target):
            raise ValueError("CSV must contain at least five aligned feature and target rows")
        if not np.isfinite(features.to_numpy(dtype=float)).all():
            raise ValueError("predictors must contain only finite numeric values")
        if target.nunique() != 2 or not set(target.unique()).issubset({0, 1}):
            raise ValueError("Outcome must contain both classes encoded as 0 and 1")
        # Zero is a missing sentinel for these clinical measurements in Pima.
        for column in cls.ZERO_MEANS_MISSING:
            if column in features.columns:
                features.loc[features[column] == 0, column] = np.nan
        return features, target

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "DiabetesRandomForest":
        """Tune forest depth and leaf size on stratified training folds."""
        if len(features) < 5 or len(features) != len(target):
            raise ValueError("features and target must align and contain at least five rows")
        self.feature_names = list(features.columns)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            features,
            target,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=target,
        )
        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "forest",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_features="sqrt",
                        random_state=self.random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        params = {
            "forest__max_depth": [4, 6, None],
            "forest__min_samples_leaf": [1, 2, 5],
            "forest__class_weight": [None, "balanced_subsample"],
        }
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        self.search = GridSearchCV(
            pipeline,
            params,
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        self.search.fit(self.X_train, self.y_train)
        self._cv_best_score = float(self.search.best_score_)
        return self

    @property
    def model(self) -> Pipeline:
        if self.search is None:
            raise RuntimeError("call fit() before accessing model")
        return self.search.best_estimator_

    def evaluate(self) -> dict[str, object]:
        """Return held-out metrics and majority-class baseline accuracy."""
        if self.search is None:
            raise RuntimeError("call fit() before evaluate()")
        predictions = self.model.predict(self.X_test)
        probabilities = self.model.predict_proba(self.X_test)[:, 1]
        baseline = np.full(len(self.y_test), int(self.y_train.mean() >= 0.5))
        return {
            "accuracy": float(accuracy_score(self.y_test, predictions)),
            "precision": float(precision_score(self.y_test, predictions, zero_division=0)),
            "recall": float(recall_score(self.y_test, predictions, zero_division=0)),
            "specificity": float(recall_score(self.y_test, predictions, pos_label=0, zero_division=0)),
            "f1": float(f1_score(self.y_test, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(self.y_test, probabilities)),
            "average_precision": float(average_precision_score(self.y_test, probabilities)),
            "confusion_matrix": confusion_matrix(self.y_test, predictions, labels=[0, 1]),
            "classification_report": classification_report(
                self.y_test,
                predictions,
                labels=[0, 1],
                target_names=["no diabetes", "diabetes"],
                zero_division=0,
            ),
            "baseline_accuracy": float(accuracy_score(self.y_test, baseline)),
        }

    def feature_importances(self) -> pd.DataFrame:
        """Return predictor importance scores, sorted descending."""
        if self.search is None:
            raise RuntimeError("call fit() before feature_importances()")
        values = self.model.named_steps["forest"].feature_importances_
        return pd.DataFrame({"feature": self.feature_names, "importance": values}).sort_values(
            "importance", ascending=False, ignore_index=True
        )

    def predict(self, patient: dict[str, float] | pd.DataFrame) -> pd.DataFrame:
        """Return predicted class and probability for new patient data."""
        if self.search is None:
            raise RuntimeError("call fit() before predict()")
        values = pd.DataFrame([patient]) if isinstance(patient, dict) else patient.copy()
        missing = sorted(set(self.feature_names) - set(values.columns))
        if missing:
            raise ValueError(f"patient data is missing features: {', '.join(missing)}")
        values = values.loc[:, self.feature_names].apply(pd.to_numeric, errors="raise")
        for column in self.ZERO_MEANS_MISSING:
            if column in values.columns:
                values.loc[values[column] == 0, column] = np.nan
        probabilities = self.model.predict_proba(values)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        return pd.DataFrame(
            {
                "prediction": predictions,
                "label": np.where(predictions == 1, "diabetes", "no diabetes"),
                "diabetes_probability": probabilities,
            }
        )

    def save_plots(self, output_path: str | Path) -> Path:
        """Save confusion matrix, ROC, and feature-importance plots."""
        try:
            import matplotlib.pyplot as plt
            from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
        except ImportError as exc:
            raise RuntimeError("plotting requires matplotlib") from exc
        path = Path(output_path)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        ConfusionMatrixDisplay.from_estimator(
            self.model,
            self.X_test,
            self.y_test,
            display_labels=["No diabetes", "Diabetes"],
            cmap="Blues",
            ax=axes[0],
            colorbar=False,
        )
        axes[0].set_title("Held-out confusion matrix")
        RocCurveDisplay.from_estimator(self.model, self.X_test, self.y_test, ax=axes[1])
        axes[1].set_title("Held-out ROC curve")
        importance = self.feature_importances().sort_values("importance")
        axes[2].barh(importance["feature"], importance["importance"], color="darkorange")
        axes[2].set_title("Feature importance")
        axes[2].set_xlabel("Mean decrease in impurity")
        fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to a Pima diabetes CSV")
    parser.add_argument("--plot", action="store_true", help="save confusion, ROC, and importance plots")
    parser.add_argument("--probability", type=float, nargs="+", help="predict from values in CSV feature order")
    args = parser.parse_args(argv)

    features, target = DiabetesRandomForest.load_data(args.csv)
    classifier = DiabetesRandomForest().fit(features, target)
    results = classifier.evaluate()
    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'diabetes.csv'}")
    print(f"Patients: {len(target)} | Predictors: {features.shape[1]} | Diabetes prevalence: {target.mean():.1%}")
    print(f"Training rows: {len(classifier.X_train)} | Test rows: {len(classifier.X_test)}")
    print(f"Best cross-validation ROC AUC: {classifier._cv_best_score:.4f}")
    print(f"Selected settings: {classifier.search.best_params_}")
    print("\nHeld-out test metrics:")
    for metric in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "average_precision"):
        print(f"  {metric.replace('_', ' ').title()}: {results[metric]:.4f}")
    print(f"  Majority-class baseline accuracy: {results['baseline_accuracy']:.4f}")
    print("\nConfusion matrix (rows=true, columns=predicted; no diabetes, diabetes):")
    print(results["confusion_matrix"])
    print("\nClassification report:")
    print(results["classification_report"])
    print("Top feature importances:")
    print(classifier.feature_importances().head(8).to_string(index=False))

    if args.probability:
        if len(args.probability) != features.shape[1]:
            parser.error(f"--probability requires {features.shape[1]} values in this order: {', '.join(features.columns)}")
        patient = dict(zip(features.columns, args.probability))
    else:
        patient = features.iloc[[0]].fillna(features.median()).iloc[0].to_dict()
    print("\nExample patient prediction:")
    print(classifier.predict(patient).to_string(index=False))
    if args.plot:
        plot_path = classifier.save_plots(Path(__file__).with_name("diabetes_random_forest.png"))
        print(f"\nPlots saved to: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
