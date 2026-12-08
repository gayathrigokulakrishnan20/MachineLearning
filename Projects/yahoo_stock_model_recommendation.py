"""Profile Yahoo daily stock data and compare a simple return model to a baseline.

This example recommends a *forecasting method*, not whether to buy or sell a
security. It predicts the next trading day's adjusted-price return using lagged
market features and compares Ridge regression with the random-walk baseline
(zero predicted return). Evaluation is chronological; rows are never shuffled.

Expected data: ``DataScience/yahoo_stocks.csv`` with Date, OHLC, Volume, and
Adj Close columns. The default CSV is resolved from the parent folder of this
script, so the script can be run from any working directory.

Requirements: pandas, numpy, scikit-learn
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


LOGGER = logging.getLogger(__name__)


class YahooStockModelRecommender:
    """Analyze daily OHLCV data and recommend a short-horizon model.

    The target is the next trading day's adjusted log return, which is more
    suitable for a simple regression baseline than raw stock prices. A Ridge
    model is evaluated against a zero-return (random-walk price) forecast using
    the last chronological portion of the data. The class does not provide
    investment advice or a buy/sell signal.

    Args:
        csv_path: Dataset path. Defaults to ``../yahoo_stocks.csv`` relative to
            this Python file.
        test_fraction: Fraction of the latest feature rows held out for testing.
        ridge_alpha: L2 regularization strength for the Ridge regression model.
    """

    REQUIRED_COLUMNS = {"Date", "Open", "High", "Low", "Close", "Volume", "Adj Close"}
    FEATURES = [
        "Return_Lag_1",
        "Return_Lag_2",
        "Return_Lag_5",
        "Return_Mean_5",
        "Return_Mean_20",
        "Return_Std_20",
        "Volume_Change_1",
        "Intraday_Range",
        "Close_Open_Return",
    ]
    TARGET = "Next_Day_Return"

    def __init__(
        self,
        csv_path: Optional[str | Path] = None,
        test_fraction: float = 0.20,
        ridge_alpha: float = 10.0,
    ) -> None:
        if not 0.05 <= test_fraction <= 0.40:
            raise ValueError("test_fraction must be between 0.05 and 0.40")
        if ridge_alpha <= 0:
            raise ValueError("ridge_alpha must be positive")

        data_dir = Path(__file__).resolve().parent.parent
        self.csv_path = Path(csv_path) if csv_path else data_dir / "yahoo_stocks.csv"
        self.test_fraction = test_fraction
        self.ridge_alpha = ridge_alpha
        self.data: Optional[pd.DataFrame] = None
        self.features: Optional[pd.DataFrame] = None
        self.latest_feature_row: Optional[pd.DataFrame] = None
        self.model: Optional[Pipeline] = None
        self.metrics: dict[str, Any] = {}
        self.recommendation: str = "Not evaluated"

    def load_data(self) -> pd.DataFrame:
        """Load, validate, and chronologically sort the CSV."""
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Stock CSV not found: {self.csv_path}")
        frame = pd.read_csv(self.csv_path)
        missing_columns = sorted(self.REQUIRED_COLUMNS.difference(frame.columns))
        if missing_columns:
            raise ValueError("CSV is missing required columns: " + ", ".join(missing_columns))
        if frame.empty:
            raise ValueError("Stock CSV has no data rows.")

        frame = frame.loc[:, ["Date", "Open", "High", "Low", "Close", "Volume", "Adj Close"]].copy()
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        if frame["Date"].isna().any():
            raise ValueError(f"Found {int(frame['Date'].isna().sum())} invalid or missing dates.")
        numeric = ["Open", "High", "Low", "Close", "Volume", "Adj Close"]
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            if frame[column].isna().any():
                raise ValueError(f"Column '{column}' contains missing or nonnumeric values.")
            if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
                raise ValueError(f"Column '{column}' contains an infinite value.")
        if (frame[["Open", "High", "Low", "Close", "Adj Close"]] <= 0).any().any():
            raise ValueError("Price columns must be greater than zero.")
        if (frame["Volume"] < 0).any():
            raise ValueError("Volume cannot be negative.")
        if frame["Date"].duplicated().any():
            duplicates = frame.loc[frame["Date"].duplicated(keep=False), "Date"].dt.strftime("%Y-%m-%d")
            raise ValueError(f"Duplicate trading dates found: {duplicates.head(5).tolist()}")

        frame = frame.sort_values("Date").reset_index(drop=True)
        if len(frame) < 100:
            raise ValueError("At least 100 daily observations are required for this example.")
        self.data = frame
        self.features = None
        self.latest_feature_row = None
        self.model = None
        self.metrics = {}
        return frame.copy()

    def profile(self) -> dict[str, Any]:
        """Return dataset coverage, schema, missingness, and price/return facts."""
        if self.data is None:
            self.load_data()
        assert self.data is not None
        frame = self.data
        adjusted_return = frame["Adj Close"].pct_change().dropna()
        return {
            "file": str(self.csv_path),
            "rows": int(len(frame)),
            "columns": list(frame.columns),
            "start_date": frame["Date"].min().date().isoformat(),
            "end_date": frame["Date"].max().date().isoformat(),
            "duplicate_dates": int(frame["Date"].duplicated().sum()),
            "missing_values": {column: int(value) for column, value in frame.isna().sum().items()},
            "first_adjusted_close": float(frame["Adj Close"].iloc[0]),
            "last_adjusted_close": float(frame["Adj Close"].iloc[-1]),
            "mean_daily_adjusted_return_percent": float(adjusted_return.mean() * 100),
            "daily_adjusted_return_std_percent": float(adjusted_return.std() * 100),
        }

    def prepare_features(self) -> pd.DataFrame:
        """Create past-only return, volatility, volume, and price-range features."""
        if self.data is None:
            self.load_data()
        assert self.data is not None
        frame = self.data.copy()

        # Adjust raw OHLC prices using Adj Close so splits/dividends do not
        # create artificial jumps in the price-derived features.
        adjustment = frame["Adj Close"] / frame["Close"]
        adjusted_open = frame["Open"] * adjustment
        adjusted_high = frame["High"] * adjustment
        adjusted_low = frame["Low"] * adjustment
        adjusted_close = frame["Adj Close"]
        daily_return = adjusted_close.pct_change()

        features = pd.DataFrame(index=frame.index)
        features["Date"] = frame["Date"]
        features["Return_Lag_1"] = daily_return.shift(1)
        features["Return_Lag_2"] = daily_return.shift(2)
        features["Return_Lag_5"] = daily_return.shift(5)
        features["Return_Mean_5"] = daily_return.shift(1).rolling(5, min_periods=5).mean()
        features["Return_Mean_20"] = daily_return.shift(1).rolling(20, min_periods=20).mean()
        features["Return_Std_20"] = daily_return.shift(1).rolling(20, min_periods=20).std()
        features["Volume_Change_1"] = frame["Volume"].pct_change().shift(1)
        features["Intraday_Range"] = (adjusted_high - adjusted_low) / adjusted_close
        features["Close_Open_Return"] = (adjusted_close - adjusted_open) / adjusted_open
        # The next day's return is the target; all feature columns above use
        # information available at the end of the current trading day.
        features = features.replace([np.inf, -np.inf], np.nan)
        inference_rows = features.dropna(subset=self.FEATURES)
        if inference_rows.empty:
            raise ValueError("Not enough data to construct features for a next-day estimate.")
        self.latest_feature_row = inference_rows.iloc[[-1]][self.FEATURES].copy()

        features[self.TARGET] = daily_return.shift(-1)
        features = features.dropna(subset=self.FEATURES + [self.TARGET]).reset_index(drop=True)
        if len(features) < 100:
            raise ValueError("Too few complete rows remain after building lag features.")
        self.features = features
        return features.copy()

    def _new_model(self) -> Pipeline:
        """Build a scaled Ridge regression pipeline."""
        return Pipeline([
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=self.ridge_alpha)),
        ])

    @staticmethod
    def _metric_bundle(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
        nonzero = np.abs(actual) > 1e-12
        direction_accuracy = (
            float(np.mean(np.sign(actual[nonzero]) == np.sign(predicted[nonzero])))
            if nonzero.any() else float("nan")
        )
        return {
            "mae_return_percentage_points": float(mean_absolute_error(actual, predicted) * 100),
            "rmse_return_percentage_points": float(np.sqrt(mean_squared_error(actual, predicted)) * 100),
            "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan"),
            "directional_accuracy": direction_accuracy,
        }

    def evaluate_and_recommend(self) -> dict[str, Any]:
        """Compare Ridge against zero-return baseline on the latest time block.

        Returns evaluation metrics for both models and a plain-language
        recommendation. The model is refitted on all feature rows afterward,
        ready for a next-trading-day estimate.
        """
        if self.features is None:
            self.prepare_features()
        assert self.features is not None
        features = self.features
        split_at = int(len(features) * (1 - self.test_fraction))
        if split_at <= 0 or split_at >= len(features):
            raise ValueError("Time-ordered split produced an empty train or test set.")
        train = features.iloc[:split_at]
        test = features.iloc[split_at:]
        X_train, y_train = train[self.FEATURES], train[self.TARGET]
        X_test, y_test = test[self.FEATURES], test[self.TARGET].to_numpy(dtype=float)

        validation_model = self._new_model()
        validation_model.fit(X_train, y_train)
        ridge_predictions = validation_model.predict(X_test)
        baseline_predictions = np.zeros_like(y_test)  # random walk: next return is zero
        ridge_metrics = self._metric_bundle(y_test, ridge_predictions)
        baseline_metrics = self._metric_bundle(y_test, baseline_predictions)

        if ridge_metrics["mae_return_percentage_points"] < baseline_metrics["mae_return_percentage_points"]:
            self.recommendation = (
                "Ridge regression beat the zero-return baseline on this chronological holdout. "
                "Keep it as an experimental short-horizon model and recheck it on newer data."
            )
            selected = "Ridge regression (experimental; lower holdout MAE)"
        else:
            self.recommendation = (
                "Ridge regression did not beat the zero-return baseline on this holdout. "
                "Use the baseline for comparison and do not treat this dataset as evidence of a reliable edge."
            )
            selected = "Zero-return / random-walk baseline"

        self.metrics = {
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_end_date": train["Date"].max().date().isoformat(),
            "test_start_date": test["Date"].min().date().isoformat(),
            "test_end_date": test["Date"].max().date().isoformat(),
            "baseline": baseline_metrics,
            "ridge_regression": ridge_metrics,
            "recommended_method": selected,
        }

        # Preserve holdout results, then refit the deployed estimator on all data.
        self.model = self._new_model()
        self.model.fit(features[self.FEATURES], features[self.TARGET])
        return dict(self.metrics)

    def predict_next_trading_day(self) -> dict[str, Any]:
        """Estimate the next trading day's adjusted close from the fitted model."""
        if self.model is None:
            raise RuntimeError("Call evaluate_and_recommend() before predicting.")
        if self.latest_feature_row is None or self.data is None:
            raise RuntimeError("Load and prepare the data before predicting.")
        estimated_return = float(self.model.predict(self.latest_feature_row)[0])
        last_adjusted_close = float(self.data["Adj Close"].iloc[-1])
        estimated_close = last_adjusted_close * (1 + estimated_return)
        return {
            "last_observation_date": self.data["Date"].iloc[-1].date().isoformat(),
            "last_adjusted_close": last_adjusted_close,
            "estimated_next_return_percent": estimated_return * 100,
            "estimated_next_adjusted_close": estimated_close,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Path to yahoo_stocks.csv")
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    recommender = YahooStockModelRecommender(
        csv_path=args.data,
        test_fraction=args.test_fraction,
        ridge_alpha=args.ridge_alpha,
    )
    profile = recommender.profile()
    metrics = recommender.evaluate_and_recommend()

    print("Yahoo stock dataset profile:")
    for name, value in profile.items():
        print(f"  {name}: {value}")
    print("\nChronological holdout metrics:")
    for model_name in ("baseline", "ridge_regression"):
        print(f"  {model_name}:")
        for name, value in metrics[model_name].items():
            print(f"    {name}: {value:.5f}")
    print(f"\nRecommended method: {metrics['recommended_method']}")
    print(recommender.recommendation)
    print("\nNext trading day estimate (not investment advice):")
    for name, value in recommender.predict_next_trading_day().items():
        print(f"  {name}: {value}")
    if profile["end_date"] < pd.Timestamp.today().date().isoformat():
        print("\nData freshness: this file ends in the past; update it before using forecasts for current conditions.")


if __name__ == "__main__":
    main()
