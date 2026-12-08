"""Analyze sales_data_sample.csv and compare simple monthly revenue forecasts.

The file contains transaction-line data. Line sales are largely determined by
``QUANTITYORDERED * PRICEEACH``; for that calculation, use arithmetic rather
than an ML model. This class focuses on the more useful forecasting question:
monthly total sales. It compares last-month, same-month-last-year, and linear
trend/seasonality forecasts with a chronological holdout.

Default input: ``../sales_data_sample.csv`` relative to this file.

Requirements: pandas, numpy, scikit-learn
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class SalesDataModelRecommender:
    """Profile transaction data and recommend a monthly sales forecasting method.

    The target is the sum of ``SALES`` per calendar month. The latest months
    form a chronological test set; the model never shuffles dates. All order
    statuses are included by default. Set ``included_statuses`` when the
    business definition should use a subset, such as fulfilled orders only.

    Args:
        csv_path: Path to ``sales_data_sample.csv``.
        test_months: Number of latest months used for holdout evaluation.
        included_statuses: Optional iterable of STATUS values to retain.
    """

    REQUIRED_COLUMNS = {
        "ORDERNUMBER", "QUANTITYORDERED", "PRICEEACH", "SALES", "ORDERDATE",
        "STATUS", "PRODUCTLINE", "PRODUCTCODE", "CUSTOMERNAME", "COUNTRY",
    }

    def __init__(
        self,
        csv_path: Optional[str | Path] = None,
        test_months: int = 6,
        included_statuses: Optional[list[str]] = None,
    ) -> None:
        if test_months < 1:
            raise ValueError("test_months must be at least 1")
        self.csv_path = Path(csv_path) if csv_path else Path(__file__).resolve().parent / 'data' / 'sales_data_sample.csv'
        self.test_months = test_months
        self.included_statuses = (
            {value.strip().casefold() for value in included_statuses}
            if included_statuses else None
        )
        self.data: Optional[pd.DataFrame] = None
        self.monthly_sales: Optional[pd.Series] = None
        self.holdout_metrics: dict[str, Any] = {}
        self.recommended_method: Optional[str] = None
        self._final_trend_model: Optional[LinearRegression] = None

    def load_data(self) -> pd.DataFrame:
        """Load, validate, and sort the transaction rows."""
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Sales CSV not found: {self.csv_path}")
        try:
            frame = pd.read_csv(self.csv_path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            # This sales sample is commonly distributed as Windows-1252 / Latin-1.
            frame = pd.read_csv(self.csv_path, encoding="cp1252")
        missing = sorted(self.REQUIRED_COLUMNS.difference(frame.columns))
        if missing:
            raise ValueError("Sales CSV is missing required columns: " + ", ".join(missing))
        frame = frame.copy()
        frame["ORDERDATE"] = pd.to_datetime(
            frame["ORDERDATE"], format="%m/%d/%Y %H:%M", errors="coerce"
        )
        if frame["ORDERDATE"].isna().any():
            raise ValueError(f"Found {int(frame['ORDERDATE'].isna().sum())} invalid order dates.")
        for column in ("QUANTITYORDERED", "PRICEEACH", "SALES"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            if frame[column].isna().any() or not np.isfinite(frame[column].to_numpy(dtype=float)).all():
                raise ValueError(f"Column '{column}' contains missing, nonnumeric, or infinite values.")
        if (frame[["QUANTITYORDERED", "PRICEEACH", "SALES"]] < 0).any().any():
            raise ValueError("Quantity, unit price, and sales values cannot be negative.")
        if frame["ORDERNUMBER"].isna().any() or frame["PRODUCTCODE"].isna().any():
            raise ValueError("ORDERNUMBER and PRODUCTCODE must be populated.")

        if self.included_statuses is not None:
            status_mask = frame["STATUS"].astype(str).str.strip().str.casefold().isin(self.included_statuses)
            frame = frame.loc[status_mask].copy()
            if frame.empty:
                raise ValueError("No rows remain after applying included_statuses.")

        self.data = frame.sort_values("ORDERDATE").reset_index(drop=True)
        self.monthly_sales = None
        self.holdout_metrics = {}
        self.recommended_method = None
        self._final_trend_model = None
        return self.data.copy()

    def profile(self) -> dict[str, Any]:
        """Return dataset size, time span, sales, and transaction dimensions."""
        if self.data is None:
            self.load_data()
        assert self.data is not None
        frame = self.data
        discrepancy = frame["SALES"] - frame["QUANTITYORDERED"] * frame["PRICEEACH"]
        return {
            "file": str(self.csv_path),
            "transaction_lines": int(len(frame)),
            "orders": int(frame["ORDERNUMBER"].nunique()),
            "products": int(frame["PRODUCTCODE"].nunique()),
            "customers": int(frame["CUSTOMERNAME"].nunique()),
            "product_lines": int(frame["PRODUCTLINE"].nunique()),
            "start_date": frame["ORDERDATE"].min().date().isoformat(),
            "end_date": frame["ORDERDATE"].max().date().isoformat(),
            "monthly_periods": int(frame["ORDERDATE"].dt.to_period("M").nunique()),
            "total_sales": float(frame["SALES"].sum()),
            "average_line_sales": float(frame["SALES"].mean()),
            "status_counts": {str(k): int(v) for k, v in frame["STATUS"].value_counts(dropna=False).items()},
            "sales_vs_quantity_times_price_max_abs_difference": float(discrepancy.abs().max()),
        }

    def build_monthly_series(self) -> pd.Series:
        """Aggregate sales by month and fill absent months with zero sales."""
        if self.data is None:
            self.load_data()
        assert self.data is not None
        series = (
            self.data.set_index("ORDERDATE")["SALES"]
            .resample("MS")
            .sum()
        )
        if len(series) < 18:
            raise ValueError("At least 18 monthly observations are needed for this comparison.")
        self.monthly_sales = series.astype(float)
        return self.monthly_sales.copy()

    @staticmethod
    def _trend_features(dates: pd.DatetimeIndex, time_index: np.ndarray) -> pd.DataFrame:
        month_angle = 2 * np.pi * dates.month.to_numpy(dtype=float) / 12.0
        return pd.DataFrame({
            "time_index": time_index.astype(float),
            "month_sin": np.sin(month_angle),
            "month_cos": np.cos(month_angle),
        })

    @staticmethod
    def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
        predicted = np.maximum(0, predicted)
        denom = float(np.abs(actual).sum())
        return {
            "mae_sales": float(mean_absolute_error(actual, predicted)),
            "rmse_sales": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan"),
            "wmape": float(np.abs(actual - predicted).sum() / denom) if denom else float("nan"),
        }

    def evaluate_and_recommend(self) -> dict[str, Any]:
        """Compare three forecasting approaches and select by holdout MAE."""
        if self.monthly_sales is None:
            self.build_monthly_series()
        assert self.monthly_sales is not None
        sales = self.monthly_sales
        holdout = max(self.test_months, int(np.ceil(len(sales) * 0.20)))
        holdout = min(holdout, len(sales) - 13)
        if holdout < 1:
            raise ValueError("Not enough monthly observations for a 12-month seasonal baseline.")
        split = len(sales) - holdout
        train_sales, test_sales = sales.iloc[:split], sales.iloc[split:]
        actual = test_sales.to_numpy(dtype=float)

        last_month_predictions = sales.shift(1).iloc[split:].to_numpy(dtype=float)
        last_year_predictions = sales.shift(12).iloc[split:].to_numpy(dtype=float)
        train_x = self._trend_features(train_sales.index, np.arange(split))
        test_x = self._trend_features(test_sales.index, np.arange(split, len(sales)))
        trend_model = LinearRegression()
        trend_model.fit(train_x, train_sales.to_numpy(dtype=float))
        trend_predictions = trend_model.predict(test_x)

        model_predictions = {
            "Previous-month baseline": last_month_predictions,
            "Same-month-last-year baseline": last_year_predictions,
            "Linear trend with annual seasonality": trend_predictions,
        }
        self.holdout_metrics = {
            name: self._metrics(actual, predicted)
            for name, predicted in model_predictions.items()
        }
        self.recommended_method = min(
            self.holdout_metrics,
            key=lambda name: self.holdout_metrics[name]["mae_sales"],
        )

        # Fit the trend model over all months for next-month estimation.
        all_x = self._trend_features(sales.index, np.arange(len(sales)))
        self._final_trend_model = LinearRegression().fit(all_x, sales.to_numpy(dtype=float))
        self.holdout_metrics["evaluation"] = {
            "train_months": int(len(train_sales)),
            "test_months": int(len(test_sales)),
            "train_end_month": train_sales.index.max().strftime("%Y-%m"),
            "test_start_month": test_sales.index.min().strftime("%Y-%m"),
            "test_end_month": test_sales.index.max().strftime("%Y-%m"),
        }
        return {
            "metrics": self.holdout_metrics,
            "recommended_method": self.recommended_method,
            "recommendation": (
                f"{self.recommended_method} had the lowest MAE on the chronological holdout. "
                "The file contains only a short sales history, so validate with newer monthly data "
                "before relying on multi-month forecasts."
            ),
        }

    def forecast_next_month(self) -> dict[str, Any]:
        """Forecast the next month's total using the selected approach."""
        if self.recommended_method is None or self.monthly_sales is None:
            raise RuntimeError("Call evaluate_and_recommend() before forecasting.")
        sales = self.monthly_sales
        next_month = sales.index[-1] + pd.offsets.MonthBegin(1)
        if self.recommended_method == "Previous-month baseline":
            forecast = float(sales.iloc[-1])
        elif self.recommended_method == "Same-month-last-year baseline":
            if len(sales) < 12:
                raise RuntimeError("At least 12 months are required for this seasonal baseline.")
            forecast = float(sales.iloc[-12])
        else:
            if self._final_trend_model is None:
                raise RuntimeError("Linear trend model was not fitted.")
            x = self._trend_features(pd.DatetimeIndex([next_month]), np.array([len(sales)]))
            forecast = float(self._final_trend_model.predict(x)[0])
        return {
            "forecast_month": next_month.strftime("%Y-%m"),
            "forecast_sales": max(0.0, forecast),
            "method": self.recommended_method,
        }

    @staticmethod
    def calculate_line_sales(quantity: float, price_each: float) -> float:
        """Calculate line revenue arithmetically when quantity and unit price are known."""
        if quantity < 0 or price_each < 0:
            raise ValueError("quantity and price_each cannot be negative")
        return float(quantity * price_each)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Path to sales_data_sample.csv")
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument(
        "--statuses", nargs="+", help="Optional STATUS values to include; default includes all statuses"
    )
    args = parser.parse_args()

    recommender = SalesDataModelRecommender(
        csv_path=args.csv,
        test_months=args.test_months,
        included_statuses=args.statuses,
    )
    profile = recommender.profile()
    result = recommender.evaluate_and_recommend()
    print("Sales dataset profile:")
    for key, value in profile.items():
        print(f"  {key}: {value}")
    print("\nChronological holdout metrics:")
    for name, metrics in result["metrics"].items():
        if name == "evaluation":
            continue
        print(f"  {name}:")
        for metric, value in metrics.items():
            print(f"    {metric}: {value:.4f}")
    print(f"\nRecommended method: {result['recommended_method']}")
    print(result["recommendation"])
    print("\nNext-month estimate:")
    print(recommender.forecast_next_month())


if __name__ == "__main__":
    main()
