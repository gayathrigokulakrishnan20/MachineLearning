"""Detect fraudulent credit card transactions with tree models.

Run from this directory::

    python Credit_Card_Fraud_Detection.py
    python Credit_Card_Fraud_Detection.py --model random_forest

By default this fits both a decision tree and random forest to the bundled
``creditcard.csv``. The dataset is heavily imbalanced, so results include
precision, recall, F1, ROC AUC, and average precision in addition to accuracy.
The ``Amount`` field is standardized using training rows only; the notebook's
``Time`` feature is excluded. Class weights help the models learn the rare
fraud class.

Dependencies: pandas, NumPy, and scikit-learn. Matplotlib is optional for --plot.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


class CreditCardFraudDetector:
    """Train and compare decision-tree models for transaction fraud detection."""

    TARGET = "Class"
    AMOUNT = "Amount"

    def __init__(self, test_size: float = 0.30, random_state: int = 42, threshold: float = 0.5) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        self.test_size = test_size
        self.random_state = random_state
        self.threshold = threshold
        self.models: dict[str, Pipeline] = {}

    @classmethod
    def load_data(cls, csv_path: Optional[str | Path] = None) -> tuple[pd.DataFrame, np.ndarray]:
        """Load and validate the anonymized credit-card transaction data."""
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'creditcard.csv'
        if not path.is_file():
            raise FileNotFoundError(f"Credit card CSV not found: {path}")
        frame = pd.read_csv(path)
        if cls.TARGET not in frame.columns or cls.AMOUNT not in frame.columns:
            raise ValueError("CSV must include 'Amount' and 'Class' columns")
        y = pd.to_numeric(frame[cls.TARGET], errors="raise").astype(int).to_numpy()
        if not set(np.unique(y)).issubset({0, 1}) or np.unique(y).size != 2:
            raise ValueError("Class must contain 0 (genuine) and 1 (fraud)")
        X = frame.drop(columns=[cls.TARGET, "Time"], errors="ignore").apply(pd.to_numeric, errors="raise")
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("transaction features must contain only finite numbers")
        return X, y

    def _make_pipeline(self, model_name: str) -> Pipeline:
        amount_scaler = ColumnTransformer(
            [("amount", StandardScaler(), [self.AMOUNT])],
            remainder="passthrough",
            verbose_feature_names_out=False,
        )
        if model_name == "decision_tree":
            estimator = DecisionTreeClassifier(
                class_weight="balanced",
                random_state=self.random_state,
                min_samples_leaf=2,
            )
        elif model_name == "random_forest":
            estimator = RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced_subsample",
                random_state=self.random_state,
                n_jobs=-1,
                min_samples_leaf=2,
            )
        else:
            raise ValueError("model_name must be 'decision_tree' or 'random_forest'")
        return Pipeline([("features", amount_scaler), ("classifier", estimator)])

    def fit(
        self,
        features: pd.DataFrame,
        labels: np.ndarray,
        model_names: Sequence[str] = ("decision_tree", "random_forest"),
    ) -> "CreditCardFraudDetector":
        """Make one stratified split and fit the requested model(s)."""
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        if len(features) != y.size or len(y) < 10 or np.unique(y).size != 2:
            raise ValueError("features and both label classes must be present and aligned")
        if self.AMOUNT not in features.columns:
            raise ValueError("features must include an Amount column")
        self.feature_names = list(features.columns)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            features,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )
        for name in model_names:
            pipeline = self._make_pipeline(name)
            pipeline.fit(self.X_train, self.y_train)
            self.models[name] = pipeline
        return self

    def evaluate(self, model_name: str) -> dict[str, object]:
        """Evaluate a fitted model on the held-out test set."""
        if model_name not in self.models:
            raise ValueError(f"model '{model_name}' has not been fitted")
        model = self.models[model_name]
        fraud_probability = model.predict_proba(self.X_test)[:, 1]
        prediction = (fraud_probability >= self.threshold).astype(np.int64)
        return {
            "accuracy": float(accuracy_score(self.y_test, prediction)),
            "precision": float(precision_score(self.y_test, prediction, zero_division=0)),
            "recall": float(recall_score(self.y_test, prediction, zero_division=0)),
            "f1": float(f1_score(self.y_test, prediction, zero_division=0)),
            "roc_auc": float(roc_auc_score(self.y_test, fraud_probability)),
            "average_precision": float(average_precision_score(self.y_test, fraud_probability)),
            "confusion_matrix": confusion_matrix(self.y_test, prediction, labels=[0, 1]),
            "report": classification_report(
                self.y_test,
                prediction,
                labels=[0, 1],
                target_names=["genuine", "fraud"],
                zero_division=0,
            ),
        }

    def predict(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Predict fraud labels and probability for new transactions."""
        if not self.models:
            raise RuntimeError("call fit() before predict()")
        missing = sorted(set(self.feature_names) - set(transactions.columns))
        if missing:
            raise ValueError(f"transactions are missing columns: {', '.join(missing)}")
        ordered = transactions.loc[:, self.feature_names]
        # Use the random forest when available; otherwise use the fitted tree.
        model = self.models.get("random_forest", self.models.get("decision_tree"))
        probabilities = model.predict_proba(ordered)[:, 1]
        predicted = (probabilities >= self.threshold).astype(np.int64)
        return pd.DataFrame(
            {
                "prediction": predicted,
                "label": np.where(predicted == 1, "fraud", "genuine"),
                "fraud_probability": probabilities,
            },
            index=transactions.index,
        )

    def save_plot(self, model_name: str, output_path: str | Path) -> Path:
        """Save the selected model's confusion matrix and precision-recall curve."""
        if model_name not in self.models:
            raise ValueError(f"model '{model_name}' has not been fitted")
        try:
            import matplotlib.pyplot as plt
            from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay
        except ImportError as exc:
            raise RuntimeError("plotting requires matplotlib") from exc
        path = Path(output_path)
        model = self.models[model_name]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        ConfusionMatrixDisplay.from_predictions(
            self.y_test,
            (model.predict_proba(self.X_test)[:, 1] >= self.threshold).astype(int),
            display_labels=["Genuine", "Fraud"],
            cmap="Blues",
            ax=axes[0],
            colorbar=False,
        )
        axes[0].set_title(f"{model_name.replace('_', ' ').title()} confusion matrix")
        PrecisionRecallDisplay.from_estimator(model, self.X_test, self.y_test, ax=axes[1])
        axes[1].set_title("Precision-recall curve")
        fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to creditcard.csv")
    parser.add_argument("--model", choices=("both", "decision_tree", "random_forest"), default="both")
    parser.add_argument("--threshold", type=float, default=0.5, help="fraud probability cutoff")
    parser.add_argument("--plot", action="store_true", help="save random-forest confusion and PR plots")
    args = parser.parse_args(argv)

    features, labels = CreditCardFraudDetector.load_data(args.csv)
    names = ("decision_tree", "random_forest") if args.model == "both" else (args.model,)
    detector = CreditCardFraudDetector(threshold=args.threshold).fit(features, labels, names)
    fraud_count = int(labels.sum())
    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'creditcard.csv'}")
    print(f"Transactions: {len(labels):,} | Features: {features.shape[1]} | Fraud: {fraud_count:,} ({labels.mean():.4%})")
    print(f"Training rows: {len(detector.X_train):,} | Test rows: {len(detector.X_test):,} | Threshold: {args.threshold:.2f}")
    for name in names:
        result = detector.evaluate(name)
        print(f"\n{name.replace('_', ' ').title()} metrics:")
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
            print(f"  {metric.replace('_', ' ').title()}: {result[metric]:.5f}")
        print("Confusion matrix (rows=true, columns=predicted; genuine, fraud):")
        print(result["confusion_matrix"])
        print(result["report"])
    if args.plot:
        plot_path = detector.save_plot(
            "random_forest" if "random_forest" in names else names[0],
            Path(__file__).with_name("credit_card_fraud_metrics.png"),
        )
        print(f"Plots saved to: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
