"""Customer churn analysis and neural-network classification example.

Run from this directory with::

    python Customer_Churn_AI_Project.py

The default input is ``customer_churn.csv`` beside this file.  Use ``--csv``
to provide another Telco customer churn CSV.  Add ``--plots`` to display the
notebook's churn and internet-service charts.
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class CustomerChurnAI:
    """Analyze Telco customers and train a neural network to predict churn."""

    TARGET = "Churn"
    DROP_COLUMNS = ("customerID",)

    def __init__(self, test_size: float = 0.25, random_state: int = 42) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        self.test_size = test_size
        self.random_state = random_state
        self.preprocessor: Optional[ColumnTransformer] = None
        self.model: Optional[Pipeline] = None

    @classmethod
    def load_data(cls, csv_path: Optional[str | Path] = None) -> pd.DataFrame:
        """Load the CSV and validate the columns required by the analysis."""
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'customer_churn.csv'
        if not path.is_file():
            raise FileNotFoundError(f"Customer churn CSV not found: {path}")
        data = pd.read_csv(path)
        required = {cls.TARGET, "gender", "SeniorCitizen", "InternetService", "PaymentMethod", "tenure", "TotalCharges"}
        missing = sorted(required - set(data.columns))
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
        return data

    @staticmethod
    def analyze_customers(data: pd.DataFrame) -> dict[str, object]:
        """Perform the notebook's requested counts and customer selections."""
        male_count = int(data["gender"].astype(str).str.strip().str.casefold().eq("male").sum())
        dsl_count = int(data["InternetService"].astype(str).str.strip().str.casefold().eq("dsl").sum())
        mailed_female_seniors = data.loc[
            data["gender"].astype(str).str.strip().str.casefold().eq("female")
            & pd.to_numeric(data["SeniorCitizen"], errors="coerce").eq(1)
            & data["PaymentMethod"].astype(str).str.strip().str.casefold().eq("mailed check")
        ].copy()
        total_charges = pd.to_numeric(data["TotalCharges"].astype(str).str.strip(), errors="coerce")
        low_tenure_or_charges = data.loc[
            pd.to_numeric(data["tenure"], errors="coerce").lt(10) | total_charges.lt(500)
        ].copy()
        return {
            "male_count": male_count,
            "dsl_count": dsl_count,
            "female_senior_mailed_check": mailed_female_seniors,
            "low_tenure_or_low_total_charges": low_tenure_or_charges,
        }

    @classmethod
    def prepare_features(cls, data: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Separate predictors and encode the Yes/No churn target as 1/0."""
        if cls.TARGET not in data:
            raise ValueError(f"Dataset must include target column {cls.TARGET!r}")
        labels = data[cls.TARGET].astype(str).str.strip().str.casefold().map({"no": 0, "yes": 1})
        if labels.isna().any():
            raise ValueError("Churn column must contain only 'Yes' and 'No'")
        features = data.drop(columns=[cls.TARGET, *[c for c in cls.DROP_COLUMNS if c in data]])
        # TotalCharges may contain blanks for new accounts; numeric coercion lets
        # the numeric pipeline impute these using the training-set median.
        if "TotalCharges" in features:
            features["TotalCharges"] = pd.to_numeric(features["TotalCharges"].astype(str).str.strip(), errors="coerce")
        if features.empty or features.shape[1] == 0:
            raise ValueError("No usable predictor columns found")
        return features, labels.to_numpy(dtype=np.int64)

    def fit(self, features: pd.DataFrame, labels: np.ndarray) -> "CustomerChurnAI":
        """Fit one-hot preprocessing and a multilayer perceptron on train rows."""
        if not isinstance(features, pd.DataFrame) or features.empty:
            raise ValueError("features must be a non-empty pandas DataFrame")
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        if len(features) != y.size or set(np.unique(y)) != {0, 1}:
            raise ValueError("features and binary labels must align and include both classes")
        x_train, x_test, y_train, y_test = train_test_split(
            features, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        numeric_columns = x_train.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = [column for column in x_train.columns if column not in numeric_columns]
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        self.preprocessor = ColumnTransformer([
            ("numeric", numeric_pipe, numeric_columns),
            ("categorical", categorical_pipe, categorical_columns),
        ])
        self.model = Pipeline([
            ("preprocessing", self.preprocessor),
            ("neural_network", MLPClassifier(
                hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                alpha=0.001, batch_size=64, learning_rate_init=0.001,
                max_iter=250, early_stopping=True, n_iter_no_change=15,
                random_state=self.random_state,
            )),
        ])
        self.model.fit(x_train, y_train)
        self._x_test, self._y_test = x_test, y_test
        self._train_size = len(y_train)
        self._numeric_columns = numeric_columns
        self._categorical_columns = categorical_columns
        return self

    def evaluate(self) -> dict[str, object]:
        """Return classification metrics on the stratified held-out test split."""
        if self.model is None or not hasattr(self, "_x_test"):
            raise RuntimeError("call fit() before evaluate()")
        predictions = self.model.predict(self._x_test)
        probabilities = self.model.predict_proba(self._x_test)[:, 1]
        return {
            "accuracy": accuracy_score(self._y_test, predictions),
            "precision": precision_score(self._y_test, predictions, zero_division=0),
            "recall": recall_score(self._y_test, predictions, zero_division=0),
            "f1": f1_score(self._y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(self._y_test, probabilities),
            "average_precision": average_precision_score(self._y_test, probabilities),
            "confusion_matrix": confusion_matrix(self._y_test, predictions, labels=[0, 1]),
            "classification_report": classification_report(
                self._y_test, predictions, labels=[0, 1],
                target_names=["no churn", "churn"], zero_division=0,
            ),
            "predictions": predictions,
            "probabilities": probabilities,
        }

    def predict(self, customers: pd.DataFrame) -> np.ndarray:
        """Predict churn labels (1 = churn) for customer feature rows."""
        if self.model is None:
            raise RuntimeError("call fit() before predict()")
        return self.model.predict(customers)

    def predict_proba(self, customers: pd.DataFrame) -> np.ndarray:
        """Return probabilities for no-churn and churn classes."""
        if self.model is None:
            raise RuntimeError("call fit() before predict_proba()")
        return self.model.predict_proba(customers)


def show_notebook_plots(data: pd.DataFrame) -> None:
    """Display the two charts requested in the source notebook."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    churn_counts = data["Churn"].value_counts().reindex(["No", "Yes"], fill_value=0)
    axes[0].pie(churn_counts, labels=churn_counts.index, autopct="%1.1f%%", startangle=90)
    axes[0].set_title("Customer churn distribution")
    internet_counts = data["InternetService"].value_counts()
    axes[1].bar(internet_counts.index.astype(str), internet_counts.values, color="steelblue")
    axes[1].set_title("Internet service distribution")
    axes[1].set_xlabel("Internet service")
    axes[1].set_ylabel("Number of customers")
    fig.tight_layout()
    plt.show()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to a Telco customer churn CSV")
    parser.add_argument("--plots", action="store_true", help="show churn and internet-service plots")
    args = parser.parse_args(argv)

    data = CustomerChurnAI.load_data(args.csv)
    analysis = CustomerChurnAI.analyze_customers(data)
    features, labels = CustomerChurnAI.prepare_features(data)
    classifier = CustomerChurnAI().fit(features, labels)
    metrics = classifier.evaluate()

    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'customer_churn.csv'}")
    print(f"Customers: {len(data):,} | Predictors: {features.shape[1]} | Churn rate: {labels.mean():.2%}")
    print(f"Train rows: {classifier._train_size:,} | Test rows: {len(classifier._y_test):,}")
    print("Notebook data manipulation:")
    print(f"  Male customers: {analysis['male_count']:,}")
    print(f"  DSL customers: {analysis['dsl_count']:,}")
    print(f"  Female senior citizens paying by mailed check: {len(analysis['female_senior_mailed_check']):,}")
    print(f"  Tenure < 10 months or total charges < $500: {len(analysis['low_tenure_or_low_total_charges']):,}")
    print("\nNeural network metrics (positive class: churn):")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
        print(f"  {key.replace('_', ' ').title()}: {metrics[key]:.4f}")
    print("Confusion matrix (rows=true, columns=predicted; no churn, churn):")
    print(metrics["confusion_matrix"])
    print("Classification report:")
    print(metrics["classification_report"])
    if args.plots:
        show_notebook_plots(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
