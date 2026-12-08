"""Beginner-friendly COVID-19 case forecasting using two local CSV datasets.

The historical file is used to train a one-day-ahead Linear Regression model.
The country-wise file is a single snapshot: it is exposed for summaries and a
comparison with the last historical date, and is deliberately not used as
training data.

Default data locations are the parent ``DataScience`` folder:

    DataScience/country_wise_latest.csv
    DataScience/covid_19_clean_complete.csv

Dependencies: pandas, numpy, scikit-learn
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


LOGGER = logging.getLogger(__name__)


class CovidCasesForecaster:
    """Load both COVID CSVs, validate them, and forecast daily new cases.

    The model learns from the historical dataset only. It predicts a country's
    next-day new confirmed cases from its previous-day cases, previous-week
    cases, trailing seven-day mean, country, WHO region, and elapsed time.
    Forecasts are recursive: each predicted day becomes an input to the next.

    Args:
        snapshot_path: Path to ``country_wise_latest.csv``. Defaults beside the
            parent of this script, in the project ``DataScience`` directory.
        history_path: Path to ``covid_19_clean_complete.csv``.
        random_state: Retained in metadata for reproducibility; the estimator
            itself is deterministic.
    """

    SNAPSHOT_COLUMNS = {
        "Country/Region", "Confirmed", "Deaths", "Recovered", "Active",
        "New cases", "WHO Region",
    }
    HISTORY_COLUMNS = {
        "Province/State", "Country/Region", "Date", "Confirmed", "Deaths",
        "Recovered", "Active", "WHO Region",
    }
    NUMERIC_FEATURES = [
        "Cases_Lag_1", "Cases_Lag_7", "Cases_Rolling_Mean_7", "Days_Since_Start",
    ]
    CATEGORICAL_FEATURES = ["Country/Region", "WHO Region"]
    TARGET = "NewCases"

    def __init__(
        self,
        snapshot_path: Optional[str | Path] = None,
        history_path: Optional[str | Path] = None,
        random_state: int = 42,
    ) -> None:
        project_data_dir = Path(__file__).resolve().parent.parent
        self.snapshot_path = Path(snapshot_path) if snapshot_path else project_data_dir / "country_wise_latest.csv"
        self.history_path = Path(history_path) if history_path else project_data_dir / "covid_19_clean_complete.csv"
        self.random_state = random_state

        self.snapshot: Optional[pd.DataFrame] = None
        self.history: Optional[pd.DataFrame] = None
        self.country_daily: Optional[pd.DataFrame] = None
        self.model: Optional[Pipeline] = None
        self.validation_metrics: dict[str, float] = {}
        self.validation_dates: tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]] = (None, None)
        self.negative_revision_count = 0

    @staticmethod
    def _check_file(path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Required CSV file was not found: {path}")

    @staticmethod
    def _check_columns(frame: pd.DataFrame, expected: set[str], label: str) -> None:
        missing = sorted(expected.difference(frame.columns))
        if missing:
            raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")

    @staticmethod
    def _coerce_numeric(
        frame: pd.DataFrame,
        columns: list[str],
        label: str,
        allow_negative: Optional[set[str]] = None,
    ) -> None:
        allow_negative = allow_negative or set()
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            if frame[column].isna().any():
                count = int(frame[column].isna().sum())
                raise ValueError(f"{label} contains {count} missing or nonnumeric values in '{column}'.")
            finite_values = np.isfinite(frame[column].to_numpy(dtype=np.float64))
            if not finite_values.all():
                rows = frame.index[~finite_values].tolist()[:5]
                raise ValueError(
                    f"{label} contains infinite or out-of-range values in '{column}' "
                    f"at row indices {rows}. Correct those CSV values and rerun."
                )
            # Source files can contain negative Active counts due to reporting
            # corrections/inconsistent recovered and deaths totals. Active is
            # only used for descriptive comparisons, not model training.
            if column not in allow_negative and (frame[column] < 0).any():
                raise ValueError(f"{label} contains negative values in '{column}'.")

    def load_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load and validate both CSV files; return (snapshot, history)."""
        self._check_file(self.snapshot_path)
        self._check_file(self.history_path)

        snapshot = pd.read_csv(self.snapshot_path)
        history = pd.read_csv(self.history_path)
        self._check_columns(snapshot, self.SNAPSHOT_COLUMNS, "Country snapshot")
        self._check_columns(history, self.HISTORY_COLUMNS, "Historical dataset")
        if snapshot.empty or history.empty:
            raise ValueError("The snapshot and historical CSV files must both contain data rows.")

        snapshot["Country/Region"] = snapshot["Country/Region"].astype("string").str.strip()
        snapshot["WHO Region"] = snapshot["WHO Region"].fillna("Unknown").astype("string").str.strip()
        history["Country/Region"] = history["Country/Region"].astype("string").str.strip()
        history["Province/State"] = history["Province/State"].fillna("").astype("string").str.strip()
        history["WHO Region"] = history["WHO Region"].fillna("Unknown").astype("string").str.strip()
        history["Date"] = pd.to_datetime(history["Date"], errors="coerce")
        if history["Date"].isna().any():
            raise ValueError("Historical dataset contains invalid or missing dates.")

        self._coerce_numeric(
            snapshot,
            ["Confirmed", "Deaths", "Recovered", "Active", "New cases"],
            "Country snapshot",
            allow_negative={"Active"},
        )
        self._coerce_numeric(
            history,
            ["Confirmed", "Deaths", "Recovered", "Active"],
            "Historical dataset",
            allow_negative={"Active"},
        )
        if snapshot["Country/Region"].isna().any() or history["Country/Region"].isna().any():
            raise ValueError("Country/Region contains missing values.")

        duplicate_snapshot_countries = snapshot["Country/Region"].duplicated(keep=False)
        if duplicate_snapshot_countries.any():
            values = snapshot.loc[duplicate_snapshot_countries, "Country/Region"].unique().tolist()
            raise ValueError(f"Snapshot has duplicate country rows: {values[:8]}")

        duplicate_history_keys = history.duplicated(
            ["Country/Region", "Province/State", "Date"], keep=False
        )
        if duplicate_history_keys.any():
            count = int(duplicate_history_keys.sum())
            raise ValueError(f"Historical dataset has {count} duplicate country/province/date rows.")

        self.snapshot = snapshot
        self.history = history.sort_values("Date").reset_index(drop=True)
        self.country_daily = None
        self.model = None
        self.validation_metrics = {}
        return self.snapshot, self.history

    def prepare_daily_cases(self) -> pd.DataFrame:
        """Aggregate history to countries and derive daily new confirmed cases.

        If a country/date has both an all-country row and province rows, the
        province rows are used and the all-country row is ignored to prevent
        double-counting. Negative changes caused by historical corrections are
        counted and clipped to zero for nonnegative case forecasting.
        """
        if self.history is None:
            self.load_data()
        assert self.history is not None

        history = self.history.copy()
        country_date = ["Country/Region", "Date"]
        has_province_rows = history.groupby(country_date, sort=False)["Province/State"].transform(
            lambda values: values.str.strip().ne("").any()
        )
        is_detail_row = history["Province/State"].str.strip().ne("")
        selected = history.loc[(~has_province_rows) | is_detail_row].copy()

        daily = (
            selected.groupby(country_date, as_index=False, sort=True)
            .agg(
                Confirmed=("Confirmed", "sum"),
                Deaths=("Deaths", "sum"),
                Recovered=("Recovered", "sum"),
                Active=("Active", "sum"),
                **{"WHO Region": ("WHO Region", "first")},
            )
            .sort_values(["Country/Region", "Date"])
            .reset_index(drop=True)
        )

        changes = daily.groupby("Country/Region", sort=False)["Confirmed"].diff()
        first_observation = daily.groupby("Country/Region", sort=False).cumcount().eq(0)
        changes = changes.where(~first_observation, daily["Confirmed"])
        self.negative_revision_count = int(changes.lt(0).sum())
        daily[self.TARGET] = changes.clip(lower=0).fillna(0).astype(float)
        self.country_daily = daily
        return daily.copy()

    def summarize_data(self) -> dict[str, Any]:
        """Return sizes, date coverage, missing province count, and corrections."""
        if self.snapshot is None or self.history is None:
            self.load_data()
        if self.country_daily is None:
            self.prepare_daily_cases()
        assert self.snapshot is not None and self.history is not None and self.country_daily is not None
        return {
            "snapshot_rows": int(len(self.snapshot)),
            "snapshot_countries": int(self.snapshot["Country/Region"].nunique()),
            "historical_rows": int(len(self.history)),
            "historical_countries": int(self.history["Country/Region"].nunique()),
            "country_date_rows_after_aggregation": int(len(self.country_daily)),
            "province_series_count": int(
                self.history[["Country/Region", "Province/State"]].drop_duplicates().shape[0]
            ),
            "history_start": self.history["Date"].min().date().isoformat(),
            "history_end": self.history["Date"].max().date().isoformat(),
            "unique_dates": int(self.history["Date"].nunique()),
            "blank_province_rows": int(self.history["Province/State"].eq("").sum()),
            "negative_case_corrections_clipped": self.negative_revision_count,
        }

    def compare_latest_snapshot(self) -> pd.DataFrame:
        """Compare snapshot totals with country aggregates on the history end date."""
        if self.snapshot is None or self.country_daily is None:
            if self.history is None:
                self.load_data()
            self.prepare_daily_cases()
        assert self.snapshot is not None and self.country_daily is not None
        latest_date = self.country_daily["Date"].max()
        latest = self.country_daily.loc[
            self.country_daily["Date"].eq(latest_date),
            ["Country/Region", "Confirmed", "Deaths", "Recovered", "Active", self.TARGET],
        ].rename(columns={
            "Confirmed": "History Confirmed",
            "Deaths": "History Deaths",
            "Recovered": "History Recovered",
            "Active": "History Active",
            self.TARGET: "History New Cases",
        })
        snapshot_columns = [
            "Country/Region", "Confirmed", "Deaths", "Recovered", "Active", "New cases",
        ]
        result = self.snapshot[snapshot_columns].merge(latest, on="Country/Region", how="outer", indicator=True)
        result["Snapshot Date (assumed)"] = latest_date
        return result.sort_values("Country/Region").reset_index(drop=True)

    def _make_features(self) -> pd.DataFrame:
        """Create leak-safe lag features from past daily new case counts."""
        if self.country_daily is None:
            self.prepare_daily_cases()
        assert self.country_daily is not None
        data = self.country_daily.copy().sort_values(["Country/Region", "Date"]).reset_index(drop=True)
        grouped = data.groupby("Country/Region", sort=False)[self.TARGET]
        data["Cases_Lag_1"] = grouped.shift(1)
        data["Cases_Lag_7"] = grouped.shift(7)
        prior_cases = data.groupby("Country/Region", sort=False)[self.TARGET].shift(1)
        rolling = prior_cases.groupby(data["Country/Region"], sort=False).rolling(
            window=7, min_periods=7
        ).mean()
        data["Cases_Rolling_Mean_7"] = rolling.reset_index(level=0, drop=True).sort_index()
        data["Days_Since_Start"] = (data["Date"] - data["Date"].min()).dt.days.astype(float)
        finite_mask = np.isfinite(data[self.NUMERIC_FEATURES + [self.TARGET]].to_numpy(dtype=np.float64)).all(axis=1)
        if not finite_mask.all():
            bad_rows = data.loc[~finite_mask, ["Country/Region", "Date"]].head(5)
            examples = bad_rows.to_dict(orient="records")
            raise ValueError(
                "Non-finite forecasting features were produced while aggregating the historical data. "
                f"Check the source counts for these country/date rows: {examples}"
            )
        return data.dropna(subset=self.NUMERIC_FEATURES + [self.TARGET]).reset_index(drop=True)

    @classmethod
    def _new_model(cls) -> Pipeline:
        """Build the preprocessing and regression pipeline."""
        preprocessing = ColumnTransformer(
            transformers=[
                ("numeric", StandardScaler(), cls.NUMERIC_FEATURES),
                ("categorical", OneHotEncoder(handle_unknown="ignore"), cls.CATEGORICAL_FEATURES),
            ],
            remainder="drop",
        )
        return Pipeline([
            ("preprocessor", preprocessing),
            ("regressor", LinearRegression()),
        ])

    def fit(self, validation_days: int = 14) -> dict[str, float]:
        """Evaluate on the latest dates, then fit the final model on all history.

        The target is log1p-transformed during fitting to reduce the influence
        of very large countries. Returned metrics are measured after converting
        predictions back to case counts.
        """
        if validation_days < 1:
            raise ValueError("validation_days must be at least 1")
        if self.history is None or self.snapshot is None:
            self.load_data()
        if self.country_daily is None:
            self.prepare_daily_cases()
        features = self._make_features()
        available_dates = np.sort(features["Date"].unique())
        if validation_days >= len(available_dates):
            raise ValueError(
                f"validation_days ({validation_days}) must be less than the "
                f"{len(available_dates)} available feature dates."
            )

        validation_start = pd.Timestamp(available_dates[-validation_days])
        train = features.loc[features["Date"] < validation_start]
        valid = features.loc[features["Date"] >= validation_start]
        if train.empty or valid.empty:
            raise ValueError("The chronological train/validation split produced an empty partition.")

        columns = self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES
        validation_model = self._new_model()
        validation_model.fit(train[columns], np.log1p(train[self.TARGET].to_numpy()))
        predicted_log = validation_model.predict(valid[columns])
        predicted = np.maximum(0.0, np.expm1(predicted_log))
        actual = valid[self.TARGET].to_numpy(dtype=float)
        self.validation_metrics = {
            "mae_cases": float(mean_absolute_error(actual, predicted)),
            "rmse_cases": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan"),
        }
        self.validation_dates = (validation_start, features["Date"].max())

        # Refit for deployment after preserving the chronological holdout metrics.
        self.model = self._new_model()
        self.model.fit(features[columns], np.log1p(features[self.TARGET].to_numpy()))
        LOGGER.info(
            "Final model fitted on %d rows; validation dates %s through %s.",
            len(features), self.validation_dates[0], self.validation_dates[1],
        )
        return dict(self.validation_metrics)

    def forecast_country(self, country: str, horizon_days: int = 7) -> pd.DataFrame:
        """Forecast daily new confirmed cases for one country.

        Returns one row per future day with ``Country/Region``, ``Date``, and
        ``Predicted New Cases``. The model must be fitted first.
        """
        if horizon_days < 1:
            raise ValueError("horizon_days must be at least 1")
        if self.model is None:
            raise RuntimeError("Call fit() before forecast_country().")
        if self.country_daily is None:
            raise RuntimeError("Country history is not loaded; call fit() first.")

        country_rows = self.country_daily.loc[
            self.country_daily["Country/Region"].eq(country)
        ].sort_values("Date")
        if country_rows.empty:
            choices = sorted(self.country_daily["Country/Region"].unique().tolist())
            raise ValueError(f"Unknown country '{country}'. Example available names: {choices[:10]}")
        if len(country_rows) < 7:
            raise ValueError(f"At least 7 historical daily rows are required to forecast '{country}'.")

        values = country_rows[self.TARGET].astype(float).tolist()
        region_values = country_rows["WHO Region"].dropna().astype(str)
        who_region = region_values.mode().iloc[0] if not region_values.empty else "Unknown"
        history_start = country_rows["Date"].min()
        last_date = country_rows["Date"].max()
        output = []

        for step in range(1, horizon_days + 1):
            future_date = last_date + pd.Timedelta(days=step)
            row = {
                "Cases_Lag_1": values[-1],
                "Cases_Lag_7": values[-7],
                "Cases_Rolling_Mean_7": float(np.mean(values[-7:])),
                "Days_Since_Start": float((future_date - history_start).days),
                "Country/Region": country,
                "WHO Region": who_region,
            }
            predicted_log = float(self.model.predict(pd.DataFrame([row]))[0])
            predicted_cases = max(0.0, float(np.expm1(predicted_log)))
            values.append(predicted_cases)
            output.append({
                "Country/Region": country,
                "Date": future_date,
                "Predicted New Cases": predicted_cases,
            })
        return pd.DataFrame(output)

    def snapshot_top_countries(self, metric: str = "New cases", count: int = 10) -> pd.DataFrame:
        """Return the highest snapshot countries for a numeric field."""
        if count < 1:
            raise ValueError("count must be at least 1")
        if self.snapshot is None:
            self.load_data()
        assert self.snapshot is not None
        if metric not in self.snapshot.columns:
            raise ValueError(f"Unknown snapshot metric '{metric}'.")
        if not pd.api.types.is_numeric_dtype(self.snapshot[metric]):
            raise ValueError(f"Snapshot metric '{metric}' must be numeric.")
        return self.snapshot.nlargest(count, metric).reset_index(drop=True)


def main() -> None:
    """Run a compact example for India and print validation metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Path to country_wise_latest.csv")
    parser.add_argument("--history", type=Path, help="Path to covid_19_clean_complete.csv")
    parser.add_argument("--country", default="India", help="Country/Region name to forecast")
    parser.add_argument("--horizon", type=int, default=7, help="Number of future days to forecast")
    parser.add_argument("--validation-days", type=int, default=14, help="Latest days held out for evaluation")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    forecaster = CovidCasesForecaster(snapshot_path=args.snapshot, history_path=args.history)
    forecaster.load_data()
    summary = forecaster.summarize_data()
    metrics = forecaster.fit(validation_days=args.validation_days)

    print("Dataset summary:")
    for name, value in summary.items():
        print(f"  {name}: {value}")
    print("\nChronological holdout metrics (daily cases):")
    for name, value in metrics.items():
        print(f"  {name}: {value:.3f}")
    print("\nHighest countries in snapshot by new cases:")
    print(forecaster.snapshot_top_countries("New cases", count=5)[
        ["Country/Region", "New cases", "1 week % increase", "WHO Region"]
    ].to_string(index=False))
    print(f"\n{args.horizon}-day forecast for {args.country}:")
    print(forecaster.forecast_country(args.country, horizon_days=args.horizon).to_string(index=False))


if __name__ == "__main__":
    main()
