"""Class-based EDA and credit-score classification for credit_score.csv."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class CreditScoreEDA:
    """Explore the credit-score dataset and fit a logistic regression classifier."""

    DATA_FILE = "credit_score.csv"
    DROP_COLUMNS = ["ID", "Customer_ID", "Name", "SSN", "Type_of_Loan", "Credit_History_Age"]
    NUMERIC_COLUMNS = [
        "Age",
        "Annual_Income",
        "Monthly_Inhand_Salary",
        "Num_Bank_Accounts",
        "Num_Credit_Card",
        "Interest_Rate",
        "Num_of_Loan",
        "Delay_from_due_date",
        "Num_of_Delayed_Payment",
        "Changed_Credit_Limit",
        "Num_Credit_Inquiries",
        "Outstanding_Debt",
        "Credit_Utilization_Ratio",
        "Total_EMI_per_month",
        "Amount_invested_monthly",
        "Monthly_Balance",
    ]
    MISSING_MARKERS = {"", "_", "__", "_______", "!@9#%8", "nan", "none", "null"}

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parent
        self.data: pd.DataFrame | None = None
        self.cleaned_data: pd.DataFrame | None = None
        self.model: Pipeline | None = None

    def load_data(self) -> pd.DataFrame:
        """Load the source CSV without relying on the notebook author's local path."""
        path = self.data_dir / self.DATA_FILE
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")
        self.data = pd.read_csv(path, low_memory=False)
        self.data.columns = self.data.columns.astype(str).str.strip()
        return self.data

    def describe(self) -> pd.DataFrame:
        """Return descriptive statistics for all source columns."""
        if self.data is None:
            self.load_data()
        assert self.data is not None
        return self.data.describe(include="all").transpose()

    def missing_values(self) -> pd.Series:
        """Return nonzero missing-value counts by column."""
        if self.data is None:
            self.load_data()
        assert self.data is not None
        counts = self.data.isna().sum()
        return counts[counts > 0].sort_values(ascending=False)

    def clean_data(self) -> pd.DataFrame:
        """Clean numeric text and missing markers, then remove identifier fields."""
        if self.data is None:
            self.load_data()
        assert self.data is not None
        frame = self.data.drop(columns=self.DROP_COLUMNS, errors="ignore").copy()

        for column in frame.select_dtypes(include=["object", "string"]).columns:
            values = frame[column].astype("string").str.strip()
            values = values.str.replace(r"^_+$", "", regex=True)
            frame[column] = values.mask(values.str.lower().isin(self.MISSING_MARKERS))

        for column in self.NUMERIC_COLUMNS:
            if column in frame.columns:
                values = frame[column].astype("string").str.replace("_", "", regex=False)
                frame[column] = pd.to_numeric(values, errors="coerce")

        if "Credit_Score" not in frame.columns:
            raise ValueError("credit_score.csv must contain a Credit_Score target column")
        frame["Credit_Score"] = frame["Credit_Score"].astype("string").str.strip()
        frame = frame.dropna(subset=["Credit_Score"])
        self.cleaned_data = frame
        return frame

    def age_outlier_bounds(self) -> tuple[float, float]:
        """Return Tukey IQR bounds for Age, matching the notebook's boxplot check."""
        frame = self.cleaned_data if self.cleaned_data is not None else self.clean_data()
        if "Age" not in frame.columns:
            raise ValueError("Dataset does not contain an Age column")
        q1, q3 = frame["Age"].quantile([0.25, 0.75])
        iqr = q3 - q1
        return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)

    def plot_age_boxplot(self, show: bool = True) -> tuple[Any, Any]:
        """Plot cleaned ages and the notebook's IQR outlier bounds."""
        frame = self.cleaned_data if self.cleaned_data is not None else self.clean_data()
        low, high = self.age_outlier_bounds()
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.boxplot(frame["Age"].dropna())
        axis.axhline(low, color="red", linestyle="--", label=f"IQR bounds: {low:.1f}–{high:.1f}")
        axis.axhline(high, color="red", linestyle="--")
        axis.set(title="Credit score customer age distribution", ylabel="Age")
        axis.legend()
        figure.tight_layout()
        if show:
            plt.show()
        return figure, axis

    def plot_score_distribution(self, show: bool = True) -> tuple[Any, Any]:
        """Plot the number of rows in each Credit_Score class."""
        frame = self.cleaned_data if self.cleaned_data is not None else self.clean_data()
        counts = frame["Credit_Score"].value_counts().sort_index()
        figure, axis = plt.subplots(figsize=(7, 4))
        counts.plot(kind="bar", ax=axis)
        axis.set(title="Credit score class distribution", xlabel="Credit score", ylabel="Rows")
        figure.tight_layout()
        if show:
            plt.show()
        return figure, axis

    def train_classifier(self, test_size: float = 0.2, random_state: int = 42) -> dict[str, Any]:
        """Fit logistic regression with imputation and one-hot encoding."""
        frame = self.cleaned_data if self.cleaned_data is not None else self.clean_data()
        features = frame.drop(columns="Credit_Score")
        target = frame["Credit_Score"].astype(str)
        if target.nunique() < 2:
            raise ValueError("At least two Credit_Score classes are required for classification")

        numeric = features.select_dtypes(include="number").columns.tolist()
        categorical = [column for column in features.columns if column not in numeric]
        # pandas StringDtype uses pd.NA, which sklearn's SimpleImputer may not
        # handle in object arrays. Normalize categorical missing values to np.nan.
        for column in categorical:
            features[column] = features[column].astype(object).where(features[column].notna(), np.nan)
        transformers = []
        if numeric:
            numeric_pipeline = Pipeline(
                steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
            )
            transformers.append(("numeric", numeric_pipeline, numeric))
        if categorical:
            categorical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]
            )
            transformers.append(("categorical", categorical_pipeline, categorical))

        self.model = Pipeline(
            steps=[
                ("preprocessing", ColumnTransformer(transformers=transformers)),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        )
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=test_size,
            random_state=random_state,
            stratify=target,
        )
        self.model.fit(X_train, y_train)
        predicted = self.model.predict(X_test)
        labels = list(self.model.named_steps["classifier"].classes_)
        return {
            "accuracy": accuracy_score(y_test, predicted),
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=labels),
            "classification_report": classification_report(y_test, predicted, zero_division=0),
            "labels": labels,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="folder containing credit_score.csv")
    parser.add_argument("--show", action="store_true", help="display the age and class plots")
    args = parser.parse_args()

    analysis = CreditScoreEDA(args.data_dir)
    data = analysis.load_data()
    print(f"Loaded {len(data):,} rows and {len(data.columns)} columns from {analysis.DATA_FILE}")
    missing = analysis.missing_values()
    print("\nMissing values:")
    print(missing if not missing.empty else "No missing values")
    print("\nDescriptive statistics:")
    print(analysis.describe())
    cleaned = analysis.clean_data()
    print(f"\nCleaned data: {len(cleaned):,} rows, {len(cleaned.columns)} columns")
    print(f"Age outlier bounds (IQR): {analysis.age_outlier_bounds()}")
    if args.show:
        analysis.plot_age_boxplot()
        analysis.plot_score_distribution()

    result = analysis.train_classifier()
    print(f"\nLogistic regression accuracy: {result['accuracy']:.4f}")
    print("Confusion matrix (labels: " + ", ".join(result["labels"]) + "):")
    print(result["confusion_matrix"])
    print("\nClassification report:")
    print(result["classification_report"])


if __name__ == "__main__":
    main()
