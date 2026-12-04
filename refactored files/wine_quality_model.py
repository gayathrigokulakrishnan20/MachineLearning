"""Class-based analysis and model comparison for red and white wine quality.

The two CSVs contain physicochemical measurements and an ordinal quality score.
This example treats quality as a numeric target and compares Ridge regression
and Random Forest regression with a median baseline. It reports regression
metrics plus rounded-score accuracy and the share of predictions within one
quality point.

Default files:
    ../winequality_red.csv
    ../winequality_white.csv

Requirements: pandas, numpy, scikit-learn
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class WineQualityModel:
    """Load red/white wine data, compare regressors, and predict quality scores.

    Args:
        red_csv: Optional path to the red wine dataset.
        white_csv: Optional path to the white wine dataset.
        test_size: Fraction held out for final evaluation.
        random_state: Reproducible train/test split and Random Forest seed.
    """

    REQUIRED_COLUMNS = {
        "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
        "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
        "pH", "sulphates", "alcohol", "quality",
    }
    TARGET = "quality"
    TYPE_COLUMN = "wine_type"

    def __init__(
        self,
        red_csv: Optional[str | Path] = None,
        white_csv: Optional[str | Path] = None,
        test_size: float = 0.20,
        random_state: int = 42,
    ) -> None:
        if not 0.05 <= test_size <= 0.40:
            raise ValueError("test_size must be between 0.05 and 0.40")
        base = Path(__file__).resolve().parent.parent
        self.red_csv = Path(red_csv) if red_csv else base / "winequality_red.csv"
        self.white_csv = Path(white_csv) if white_csv else base / "winequality_white.csv"
        self.test_size = test_size
        self.random_state = random_state
        self.data: Optional[pd.DataFrame] = None
        self.feature_columns: list[str] = []
        self.models: dict[str, Any] = {}
        self.results: dict[str, Any] = {}
        self.best_model_name: Optional[str] = None

    def _read_wine_file(self, path: Path, wine_type: str) -> pd.DataFrame:
        if not path.is_file():
            raise FileNotFoundError(f"Wine dataset not found: {path}")
        frame = pd.read_csv(path, sep=";")
        # Accept comma-separated versions as well as the standard semicolon CSV.
        if len(frame.columns) == 1:
            frame = pd.read_csv(path)
        missing = sorted(self.REQUIRED_COLUMNS.difference(frame.columns))
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
        frame = frame[list(sorted(self.REQUIRED_COLUMNS))].copy()
        for column in self.REQUIRED_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame.isna().any().any():
            counts = frame.isna().sum()
            details = {key: int(value) for key, value in counts[counts > 0].items()}
            raise ValueError(f"{path.name} contains missing or nonnumeric values: {details}")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError(f"{path.name} contains infinite values.")
        if not frame[self.TARGET].between(0, 10).all():
            raise ValueError(f"{path.name} quality scores must be between 0 and 10.")
        if not np.allclose(frame[self.TARGET], np.round(frame[self.TARGET])):
            raise ValueError(f"{path.name} quality scores must be whole numbers.")
        frame[self.TYPE_COLUMN] = wine_type
        return frame

    def load_data(self) -> pd.DataFrame:
        """Load both files and return one combined dataset with a wine type label."""
        red = self._read_wine_file(self.red_csv, "red")
        white = self._read_wine_file(self.white_csv, "white")
        combined = pd.concat([red, white], ignore_index=True)
        self.data = combined
        self.feature_columns = [column for column in combined.columns if column != self.TARGET]
        self.models = {}
        self.results = {}
        self.best_model_name = None
        return combined.copy()

    def profile(self) -> dict[str, Any]:
        """Return row counts, missing-value counts, score distribution, and ranges."""
        if self.data is None:
            self.load_data()
        assert self.data is not None
        frame = self.data
        score_counts = (
            frame.groupby([self.TYPE_COLUMN, self.TARGET], observed=True)
            .size()
            .rename("count")
            .reset_index()
        )
        return {
            "red_rows": int((frame[self.TYPE_COLUMN] == "red").sum()),
            "white_rows": int((frame[self.TYPE_COLUMN] == "white").sum()),
            "combined_rows": int(len(frame)),
            "chemical_features": int(len(self.feature_columns) - 1),
            "quality_min": int(frame[self.TARGET].min()),
            "quality_max": int(frame[self.TARGET].max()),
            "quality_mean": float(frame[self.TARGET].mean()),
            "missing_values": {key: int(value) for key, value in frame.isna().sum().items()},
            "quality_counts_by_type": score_counts,
        }

    @staticmethod
    def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
        rounded = np.clip(np.rint(predicted), 0, 10)
        return {
            "mae_quality_points": float(mean_absolute_error(actual, predicted)),
            "rmse_quality_points": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)),
            "rounded_score_accuracy": float(np.mean(rounded == actual)),
            "within_one_quality_point": float(np.mean(np.abs(rounded - actual) <= 1)),
        }

    def fit_and_evaluate(self) -> dict[str, Any]:
        """Compare a median baseline, Ridge, and Random Forest on a holdout set.

        The split is stratified by the quality score. The selected model is then
        refitted on all rows so it is ready for use through ``predict_quality``.
        Random Forest is selected only if it beats the other learned model by
        MAE; Ridge is selected otherwise. The baseline remains available for
        comparison.
        """
        if self.data is None:
            self.load_data()
        assert self.data is not None
        frame = self.data
        X = pd.get_dummies(frame[self.feature_columns], columns=[self.TYPE_COLUMN], dtype=float)
        self.feature_columns = list(X.columns)
        y = frame[self.TARGET].astype(float)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y.astype(int),
        )

        candidates = {
            "Median baseline": DummyRegressor(strategy="median"),
            "Ridge regression": Pipeline([
                ("scale", StandardScaler()),
                ("ridge", Ridge(alpha=10.0)),
            ]),
            "Random Forest regression": RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                max_features=1.0,
                random_state=self.random_state,
                n_jobs=-1,
            ),
        }
        holdout_results: dict[str, dict[str, float]] = {}
        for name, estimator in candidates.items():
            estimator.fit(X_train, y_train)
            predictions = estimator.predict(X_test)
            holdout_results[name] = self._metrics(y_test.to_numpy(), predictions)

        self.best_model_name = min(
            candidates,
            key=lambda name: holdout_results[name]["mae_quality_points"],
        )
        self.models = candidates
        # Refit all candidates on all available rows, including baseline, so
        # each fitted estimator remains available after evaluation.
        for estimator in self.models.values():
            estimator.fit(X, y)

        self.results = {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "metrics": holdout_results,
            "recommended_model": self.best_model_name,
            "recommendation": (
                "The median baseline had the lowest holdout MAE. The tested data "
                "does not show that either learned model improves on predicting "
                "the typical quality score."
                if self.best_model_name == "Median baseline"
                else f"{self.best_model_name} had the lowest holdout MAE, including "
                "against the median baseline. Check the metrics and repeat with "
                "cross-validation before relying on it."
            ),
        }
        return self.results

    def predict_quality(self, chemistry: dict[str, float], wine_type: str) -> float:
        """Predict a quality score for one wine measurement row.

        ``chemistry`` must contain the 11 feature names from the CSV, excluding
        ``quality``. ``wine_type`` must be ``red`` or ``white``.
        """
        if not self.models or self.best_model_name is None:
            raise RuntimeError("Call fit_and_evaluate() before predict_quality().")
        wine_type = wine_type.strip().lower()
        if wine_type not in {"red", "white"}:
            raise ValueError("wine_type must be 'red' or 'white'.")
        required = self.REQUIRED_COLUMNS - {self.TARGET}
        missing = sorted(required.difference(chemistry))
        if missing:
            raise ValueError("Missing chemistry features: " + ", ".join(missing))
        row = {name: float(chemistry[name]) for name in required}
        row[self.TYPE_COLUMN] = wine_type
        encoded = pd.get_dummies(pd.DataFrame([row]), columns=[self.TYPE_COLUMN], dtype=float)
        encoded = encoded.reindex(columns=self.feature_columns, fill_value=0.0)
        raw = float(self.models[self.best_model_name].predict(encoded)[0])
        return float(np.clip(raw, 0, 10))

    def top_feature_importances(self, count: int = 10) -> pd.DataFrame:
        """Return the strongest Random Forest feature importances."""
        if count < 1:
            raise ValueError("count must be at least 1")
        if "Random Forest regression" not in self.models:
            raise RuntimeError("Call fit_and_evaluate() before requesting feature importances.")
        estimator = self.models["Random Forest regression"]
        values = getattr(estimator, "feature_importances_", None)
        if values is None:
            raise RuntimeError("The fitted Random Forest does not expose feature importances.")
        result = pd.DataFrame({"feature": self.feature_columns, "importance": values})
        return result.sort_values("importance", ascending=False).head(count).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--red-csv", type=Path, help="Path to winequality_red.csv")
    parser.add_argument("--white-csv", type=Path, help="Path to winequality_white.csv")
    parser.add_argument("--test-size", type=float, default=0.20)
    args = parser.parse_args()

    example = WineQualityModel(red_csv=args.red_csv, white_csv=args.white_csv, test_size=args.test_size)
    profile = example.profile()
    result = example.fit_and_evaluate()

    print("Wine quality dataset profile:")
    for key, value in profile.items():
        if key != "quality_counts_by_type":
            print(f"  {key}: {value}")
    print("\nQuality counts by wine type:")
    print(profile["quality_counts_by_type"].to_string(index=False))
    print("\nHoldout model metrics:")
    for model_name, metrics in result["metrics"].items():
        print(f"  {model_name}:")
        for metric, value in metrics.items():
            print(f"    {metric}: {value:.4f}")
    print(f"\nRecommended model: {result['recommended_model']}")
    print(result["recommendation"])
    print("\nRandom Forest feature importances:")
    print(example.top_feature_importances().to_string(index=False))


if __name__ == "__main__":
    main()
