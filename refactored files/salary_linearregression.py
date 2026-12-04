"""Predict salary from years of experience with simple linear regression.

Run from this directory::

    python Assignment_LinearRegression.py

The default input is ``data.csv`` beside this file. Use ``--csv PATH`` for a
different CSV with ``YearsExperience`` and ``Salary`` columns, ``--years`` to
predict one or more experience values, or ``--plot`` to save a regression plot.

Dependencies: pandas, NumPy, and scikit-learn. Matplotlib is needed for --plot.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


class SalaryRegressionModel:
    """Fit and evaluate salary as a linear function of work experience."""

    FEATURE = "YearsExperience"
    TARGET = "Salary"

    def __init__(self, test_size: float = 0.34, random_state: int = 0) -> None:
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        self.test_size = test_size
        self.random_state = random_state
        self.model = LinearRegression()

    @classmethod
    def load_data(cls, csv_path: Optional[str | Path] = None) -> pd.DataFrame:
        """Read and validate the experience/salary data."""
        path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'data.csv'
        if not path.is_file():
            raise FileNotFoundError(f"Salary dataset not found: {path}")
        data = pd.read_csv(path)
        missing = [column for column in (cls.FEATURE, cls.TARGET) if column not in data.columns]
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
        data = data.loc[:, [cls.FEATURE, cls.TARGET]].apply(pd.to_numeric, errors="raise")
        if len(data) < 5 or not np.isfinite(data.to_numpy(dtype=float)).all():
            raise ValueError("dataset needs at least five rows with finite numeric values")
        if (data[cls.FEATURE] < 0).any():
            raise ValueError("YearsExperience cannot be negative")
        return data

    def fit(self, data: pd.DataFrame) -> "SalaryRegressionModel":
        """Split once into training and test rows, then fit the regression."""
        x = data[[self.FEATURE]].to_numpy(dtype=float)
        y = data[self.TARGET].to_numpy(dtype=float)
        if len(data) < 5 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("training data must have at least five finite rows")
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            x,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
        )
        self.model.fit(self.x_train, self.y_train)
        self.test_predictions = self.model.predict(self.x_test)
        return self

    def evaluate(self) -> dict[str, float]:
        """Return test metrics and mean-prediction baseline metrics."""
        if not hasattr(self, "test_predictions"):
            raise RuntimeError("call fit() before evaluate()")
        prediction = self.test_predictions
        baseline = np.full_like(self.y_test, self.y_train.mean())
        return {
            "mae": float(mean_absolute_error(self.y_test, prediction)),
            "mse": float(mean_squared_error(self.y_test, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(self.y_test, prediction))),
            "r2": float(r2_score(self.y_test, prediction)),
            "baseline_mae": float(mean_absolute_error(self.y_test, baseline)),
            "baseline_rmse": float(np.sqrt(mean_squared_error(self.y_test, baseline))),
        }

    def predict(self, years: float | Sequence[float]) -> np.ndarray:
        """Predict salary for one or more non-negative experience values."""
        values = np.asarray(years, dtype=float).reshape(-1, 1)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("years of experience must be finite and non-negative")
        return self.model.predict(values)

    def save_plot(self, data: pd.DataFrame, output_path: str | Path) -> Path:
        """Save the training data, fitted line, and held-out predictions."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise RuntimeError("plotting requires matplotlib") from exc
        path = Path(output_path)
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.scatter(data[self.FEATURE], data[self.TARGET], color="steelblue", label="Observed data")
        x_line = np.linspace(data[self.FEATURE].min(), data[self.FEATURE].max(), 200).reshape(-1, 1)
        ax.plot(x_line, self.model.predict(x_line), color="darkorange", label="Fitted regression line")
        ax.scatter(self.x_test[:, 0], self.test_predictions, color="crimson", marker="x", label="Test predictions")
        ax.set(title="Salary vs. Years of Experience", xlabel="Years of experience", ylabel="Salary")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="path to a CSV with YearsExperience and Salary")
    parser.add_argument("--years", type=float, nargs="+", help="experience values to predict")
    parser.add_argument("--plot", action="store_true", help="save a regression plot beside this script")
    args = parser.parse_args(argv)

    data = SalaryRegressionModel.load_data(args.csv)
    regressor = SalaryRegressionModel().fit(data)
    metrics = regressor.evaluate()
    print(f"Dataset: {args.csv or Path(__file__).resolve().parent / 'data' / 'data.csv'}")
    print(f"Rows: {len(data)} | Training rows: {len(regressor.x_train)} | Test rows: {len(regressor.x_test)}")
    print(f"Fitted equation: Salary = {regressor.model.coef_[0]:,.2f} * YearsExperience + {regressor.model.intercept_:,.2f}")
    print("\nHeld-out test metrics:")
    print(f"  MAE:  ${metrics['mae']:,.2f}")
    print(f"  MSE:  {metrics['mse']:,.2f}")
    print(f"  RMSE: ${metrics['rmse']:,.2f}")
    print(f"  R-squared: {metrics['r2']:.4f}")
    print("\nMean-prediction baseline:")
    print(f"  MAE:  ${metrics['baseline_mae']:,.2f}")
    print(f"  RMSE: ${metrics['baseline_rmse']:,.2f}")

    years = args.years if args.years else [5.0]
    print("\nExample salary predictions:")
    for years_value, salary in zip(years, regressor.predict(years)):
        print(f"  {years_value:g} years of experience: ${salary:,.2f}")
    if args.plot:
        plot_path = regressor.save_plot(data, Path(__file__).with_name("salary_regression.png"))
        print(f"\nRegression plot saved to: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
