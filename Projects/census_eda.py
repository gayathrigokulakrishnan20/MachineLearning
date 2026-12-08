\"""Class-based exploratory analysis and income classification for census data."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class CensusEDA:
    """Load census datasets, summarize them, plot distributions, and model income."""

    CENSUS_FILE = "census-income.csv"
    ADULT_FILE = "adult.csv"
    INCOME_FEATURES = ["age", "education", "gender", "marital-status", "occupation", "race"]
    CATEGORICAL_COLUMNS = ["education", "gender", "marital-status", "occupation", "race"]
    PLOT_COLUMNS = ["workclass", "education", "marital-status", "occupation", "relationship", "income", "race"]

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parent
        self.census_data: pd.DataFrame | None = None
        self.adult_data: pd.DataFrame | None = None
        self.model: Pipeline | None = None

    @staticmethod
    def _clean_columns(data: pd.DataFrame) -> pd.DataFrame:
        """Trim header whitespace and remove columns that contain no data."""
        data = data.copy()
        data.columns = [str(column).strip() for column in data.columns]
        empty_columns = [column for column in data.columns if column.startswith("Unnamed:") and data[column].isna().all()]
        return data.drop(columns=empty_columns)

    def load_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Read both CSV files from the configured data directory."""
        census_path = self.data_dir / self.CENSUS_FILE
        adult_path = self.data_dir / self.ADULT_FILE
        missing = [path.name for path in (census_path, adult_path) if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing required dataset(s) in {self.data_dir}: {', '.join(missing)}")

        self.census_data = self._clean_columns(pd.read_csv(census_path, skipinitialspace=True))
        self.adult_data = self._clean_columns(pd.read_csv(adult_path, skipinitialspace=True))
        return self.census_data, self.adult_data

    def describe_census_data(self) -> pd.DataFrame:
        """Return descriptive statistics for the census-income dataset."""
        if self.census_data is None:
            self.load_data()
        assert self.census_data is not None
        return self.census_data.describe(include="all")

    def numeric_correlations(self) -> pd.DataFrame:
        """Return pairwise correlations for numeric columns in census-income.csv."""
        if self.census_data is None:
            self.load_data()
        assert self.census_data is not None
        return self.census_data.corr(numeric_only=True)

    def plot_census_data(self, show: bool = True) -> tuple[Any, Any]:
        """Plot the age boxplot and numeric correlation heatmap from the notebook."""
        if self.census_data is None:
            self.load_data()
        assert self.census_data is not None
        if "age" not in self.census_data.columns:
            raise ValueError("census-income.csv must contain an 'age' column")

        correlations = self.numeric_correlations()
        figure, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].boxplot(self.census_data["age"].dropna())
        axes[0].set(title="Age distribution", ylabel="Age")
        image = axes[1].imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
        axes[1].set_xticks(range(len(correlations.columns)), correlations.columns, rotation=45, ha="right")
        axes[1].set_yticks(range(len(correlations.index)), correlations.index)
        axes[1].set_title("Numeric feature correlations")
        figure.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)
        figure.tight_layout()
        if show:
            plt.show()
        return figure, axes

    def plot_adult_categories(self, show: bool = True) -> tuple[Any, Any]:
        """Plot category counts for the fields explored in the notebook."""
        if self.adult_data is None:
            self.load_data()
        assert self.adult_data is not None
        columns = [column for column in self.PLOT_COLUMNS if column in self.adult_data.columns]
        if not columns:
            raise ValueError("adult.csv has none of the expected categorical columns")

        rows = (len(columns) + 1) // 2
        figure, axes = plt.subplots(rows, 2, figsize=(15, 4 * rows), squeeze=False)
        for axis, column in zip(axes.flat, columns):
            counts = self.adult_data[column].fillna("(missing)").value_counts()
            counts.plot(kind="bar", ax=axis)
            axis.set(title=f"{column} counts", xlabel=column, ylabel="Rows")
            axis.tick_params(axis="x", labelrotation=35)
        for axis in axes.flat[len(columns):]:
            axis.set_visible(False)
        figure.tight_layout()
        if show:
            plt.show()
        return figure, axes

    def train_income_classifier(self, test_size: float = 0.3, random_state: int = 1) -> dict[str, Any]:
        """Fit a random forest using the notebook's predictors and report metrics."""
        if self.adult_data is None:
            self.load_data()
        assert self.adult_data is not None
        required = set(self.INCOME_FEATURES + ["income"])
        missing = sorted(required.difference(self.adult_data.columns))
        if missing:
            raise ValueError(f"adult.csv is missing required column(s): {', '.join(missing)}")

        data = self.adult_data.dropna(subset=["income"])
        features = data[self.INCOME_FEATURES].copy()
        target = data["income"].astype(str).str.strip()
        categorical = [column for column in self.CATEGORICAL_COLUMNS if column in features.columns]
        numeric = [column for column in self.INCOME_FEATURES if column not in categorical]
        preprocessing = ColumnTransformer(
            transformers=[
                ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
                ("numeric", "passthrough", numeric),
            ]
        )
        self.model = Pipeline(
            steps=[
                ("preprocessing", preprocessing),
                ("classifier", RandomForestClassifier(random_state=random_state)),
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
        return {
            "accuracy": accuracy_score(y_test, predicted),
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=self.model.classes_),
            "classification_report": classification_report(y_test, predicted, zero_division=0),
            "labels": list(self.model.classes_),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="folder containing census-income.csv and adult.csv")
    parser.add_argument("--show", action="store_true", help="display the EDA plots")
    args = parser.parse_args()

    analysis = CensusEDA(args.data_dir)
    census, adult = analysis.load_data()
    print(f"census-income.csv: {census.shape[0]:,} rows, {census.shape[1]} columns")
    print(analysis.describe_census_data())
    print(f"\nadult.csv: {adult.shape[0]:,} rows, {adult.shape[1]} columns")
    print("\nNumeric correlations:")
    print(analysis.numeric_correlations())
    if args.show:
        analysis.plot_census_data(show=True)
        analysis.plot_adult_categories(show=True)

    result = analysis.train_income_classifier()
    print(f"\nRandom forest accuracy: {result['accuracy']:.4f}")
    print("Confusion matrix (labels: " + ", ".join(result["labels"]) + "):")
    print(result["confusion_matrix"])
    print("\nClassification report:")
    print(result["classification_report"])


if __name__ == "__main__":
    main()
