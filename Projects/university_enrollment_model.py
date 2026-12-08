"""Model enrollment-count records from two university application workbooks.

The workbooks do not contain an admit/reject decision or an individual-student
admission outcome. Their row-level target is ``pt_tot_all_races_v``, a reported
student count for institution/year/GSS-code records. This class therefore treats
the task as count regression, compares simple baselines with Ridge and Random
Forest regressors, and evaluates on the latest year to avoid a random time leak.

Default inputs, stored beside this script's parent folder:
    ../University Admissions.xls
    ../University Applications Charter.xlsx

Requirements: pandas, numpy, scikit-learn, xlrd, openpyxl
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class UniversityEnrollmentModel:
    """Forecast annual enrollment-like counts from the two workbook files.

    The main workbook contains multiple years; the Charter workbook contributes
    additional records for 2005. Exact duplicate records are removed, while
    conflicting duplicate institution/year/GSS keys raise an error. A model
    target is never used as a predictor, and the race-specific count columns
    are excluded because they are components of the all-races total.

    Args:
        admissions_path: Path to ``University Admissions.xls``.
        charter_path: Path to ``University Applications Charter.xlsx``.
        random_state: Seed used by the Random Forest estimator.
    """

    TARGET = "pt_tot_all_races_v"
    ENTITY_KEYS = ["Institution_ID", "UNITID", "School_ID", "GSS_Code"]
    CATEGORICAL_FEATURES = [
        "Institution_ID",
        "UNITID",
        "School_ID",
        "GSS_Code",
        "State_Accreditation",
        "Special_Grants",
        "Carnegie_Code",
        "School_Type_Code",
        "hdg_code",
        "Data_Source",
    ]
    NUMERIC_FEATURES = ["Year", "Previous_Enrollment"]
    RACE_COUNT_COLUMNS = [
        "pt_tot_forgn_v",
        "pt_tot_hisp_v",
        "pt_tot_indian_v",
        "pt_tot_asian_v",
        "pt_tot_black_v",
        "pt_tot_pacific_v",
        "pt_tot_white_v",
        "pt_tot_multi_non_hisp_v",
    ]
    REQUIRED_COLUMNS = {
        "Institution_ID", "UNITID", "School_ID", "GSS_Code", "Year",
        "State_Accreditation", "Special_Grants", "Carnegie_Code",
        "School_Type_Code", "hdg_code", TARGET,
    }

    def __init__(
        self,
        admissions_path: Optional[str | Path] = None,
        charter_path: Optional[str | Path] = None,
        random_state: int = 42,
    ) -> None:
        folder = Path(__file__).resolve().parent.parent
        self.admissions_path = Path(admissions_path) if admissions_path else folder / "University Admissions.xls"
        self.charter_path = Path(charter_path) if charter_path else folder / "University Applications Charter.xlsx"
        self.random_state = random_state
        self.data: Optional[pd.DataFrame] = None
        self.models: dict[str, Any] = {}
        self.results: dict[str, Any] = {}
        self.recommended_model: Optional[str] = None

    def _read_workbook(self, path: Path, source_name: str) -> pd.DataFrame:
        if not path.is_file():
            raise FileNotFoundError(f"Workbook not found: {path}")
        engines = {".xls": "xlrd", ".xlsx": "openpyxl"}
        engine = engines.get(path.suffix.lower())
        if engine is None:
            raise ValueError(
                f"Unsupported workbook format '{path.suffix}'. Use .xls or .xlsx files."
            )
        try:
            # Pin the engine so pandas won't select an optional default such as
            # python-calamine when only xlrd/openpyxl are listed requirements.
            frame = pd.read_excel(path, sheet_name=0, engine=engine)
        except ImportError as exc:
            raise RuntimeError(
                f"Reading {path.name} requires the '{engine}' package. "
                f"Install it in this environment (for example: pip install {engine})."
            ) from exc
        frame.columns = [str(column).strip() for column in frame.columns]
        missing = sorted(self.REQUIRED_COLUMNS.difference(frame.columns))
        if missing:
            raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")
        frame = frame.dropna(axis=1, how="all").copy()
        frame["Data_Source"] = source_name
        return frame

    def load_data(self) -> pd.DataFrame:
        """Load both files, validate the target/keys, and combine the rows."""
        admissions = self._read_workbook(self.admissions_path, "Admissions")
        charter = self._read_workbook(self.charter_path, "Charter")
        combined = pd.concat([admissions, charter], ignore_index=True, sort=False)

        combined["Year"] = pd.to_numeric(combined["Year"], errors="coerce")
        combined[self.TARGET] = pd.to_numeric(combined[self.TARGET], errors="coerce")
        if combined["Year"].isna().any():
            raise ValueError("Year contains missing or nonnumeric values.")
        if combined[self.TARGET].isna().any():
            raise ValueError(f"{self.TARGET} contains missing or nonnumeric values.")
        if (combined[self.TARGET] < 0).any():
            raise ValueError(f"{self.TARGET} contains negative enrollment counts.")
        if not np.allclose(combined["Year"], np.round(combined["Year"])):
            raise ValueError("Year must contain whole calendar years.")
        combined["Year"] = combined["Year"].astype(int)

        # IDs and classification codes are labels, not quantities to scale.
        for column in self.ENTITY_KEYS:
            if combined[column].isna().any():
                raise ValueError(f"Required entity key '{column}' contains missing values.")
            combined[column] = combined[column].astype(str).str.strip()
        for column in self.CATEGORICAL_FEATURES:
            if column in combined.columns:
                combined[column] = combined[column].fillna("Unknown").astype(str).str.strip()

        # Remove exact overlap, then reject conflicting duplicates at the
        # institution/GSS/year level instead of silently double-counting them.
        combined = combined.drop_duplicates().reset_index(drop=True)
        record_keys = [*self.ENTITY_KEYS, "Year"]
        duplicate_mask = combined.duplicated(record_keys, keep=False)
        if duplicate_mask.any():
            examples = combined.loc[duplicate_mask, record_keys].head(5).to_dict("records")
            raise ValueError(
                "Conflicting duplicate institution/year/GSS records found. "
                f"Review these keys before modeling: {examples}"
            )

        self.data = combined.sort_values([*self.ENTITY_KEYS, "Year"]).reset_index(drop=True)
        self.models = {}
        self.results = {}
        self.recommended_model = None
        return self.data.copy()

    def profile(self) -> dict[str, Any]:
        """Summarize source sizes, years, target distribution, and data quality."""
        if self.data is None:
            self.load_data()
        assert self.data is not None
        frame = self.data
        return {
            "combined_rows": int(len(frame)),
            "admissions_rows": int((frame["Data_Source"] == "Admissions").sum()),
            "charter_rows": int((frame["Data_Source"] == "Charter").sum()),
            "unique_institutions": int(frame["UNITID"].nunique()),
            "unique_gss_codes": int(frame["GSS_Code"].nunique()),
            "year_min": int(frame["Year"].min()),
            "year_max": int(frame["Year"].max()),
            "unique_years": int(frame["Year"].nunique()),
            "target_name": self.TARGET,
            "target_mean": float(frame[self.TARGET].mean()),
            "target_median": float(frame[self.TARGET].median()),
            "target_zero_rows": int(frame[self.TARGET].eq(0).sum()),
            "target_missing_rows": int(frame[self.TARGET].isna().sum()),
        }

    def _make_features(self) -> pd.DataFrame:
        """Add prior-record counts per institution and GSS code."""
        if self.data is None:
            self.load_data()
        assert self.data is not None
        frame = self.data.copy().sort_values([*self.ENTITY_KEYS, "Year"])
        frame["Previous_Enrollment"] = frame.groupby(self.ENTITY_KEYS, sort=False)[self.TARGET].shift(1)
        # A shifted value is valid only from an earlier year. Duplicate years
        # are already rejected in load_data().
        return frame.reset_index(drop=True)

    def _new_model(self, estimator: Any, transform_target: bool = True) -> Any:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ])
        preprocess = ColumnTransformer([
            ("numeric", numeric_pipeline, self.NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, self.CATEGORICAL_FEATURES),
        ])
        pipeline = Pipeline([("preprocess", preprocess), ("regressor", estimator)])
        if transform_target:
            return TransformedTargetRegressor(
                regressor=pipeline,
                func=np.log1p,
                inverse_func=np.expm1,
                check_inverse=False,
            )
        return pipeline

    @staticmethod
    def _regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
        predicted = np.maximum(0, predicted)
        return {
            "mae_students": float(mean_absolute_error(actual, predicted)),
            "rmse_students": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan"),
        }

    def fit_and_evaluate(self) -> dict[str, Any]:
        """Hold out the latest year, compare regressors, then fit on all records."""
        features = self._make_features()
        years = np.sort(features["Year"].unique())
        if len(years) < 2:
            raise ValueError("At least two distinct years are required for chronological evaluation.")
        test_year = int(years[-1])
        train = features.loc[features["Year"] < test_year]
        test = features.loc[features["Year"] == test_year]
        if train.empty or test.empty:
            raise ValueError("The latest-year train/test split produced an empty partition.")

        feature_columns = self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES
        X_train, y_train = train[feature_columns], train[self.TARGET].to_numpy(dtype=float)
        X_test, y_test = test[feature_columns], test[self.TARGET].to_numpy(dtype=float)
        candidates = {
            "Median baseline": self._new_model(DummyRegressor(strategy="median")),
            "Ridge regression": self._new_model(Ridge(alpha=10.0)),
            "Random Forest regression": self._new_model(RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=3,
                max_features=1.0,
                random_state=42,
                n_jobs=-1,
            )),
        }
        holdout_results: dict[str, dict[str, float]] = {}
        for name, model in candidates.items():
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            holdout_results[name] = self._regression_metrics(y_test, predictions)

        self.recommended_model = min(
            holdout_results,
            key=lambda name: holdout_results[name]["mae_students"],
        )
        self.models = candidates
        full_X = features[feature_columns]
        full_y = features[self.TARGET].to_numpy(dtype=float)
        for model in self.models.values():
            model.fit(full_X, full_y)

        self.results = {
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_through_year": int(train["Year"].max()),
            "test_year": test_year,
            "holdout_metrics": holdout_results,
            "recommended_model": self.recommended_model,
            "recommendation": (
                f"{self.recommended_model} had the lowest MAE on the {test_year} holdout. "
                "Compare this result with the median baseline; there are only five years, "
                "so the estimate needs validation on later data."
            ),
        }
        return self.results

    def predict_next_year(self) -> pd.DataFrame:
        """Estimate next-year counts for each institution/GSS group in the latest year."""
        if self.data is None or self.recommended_model is None:
            raise RuntimeError("Call fit_and_evaluate() before predict_next_year().")
        latest_year = int(self.data["Year"].max())
        latest = self.data.loc[self.data["Year"].eq(latest_year)].copy()
        latest["Previous_Enrollment"] = latest[self.TARGET]
        latest["Year"] = latest_year + 1
        feature_columns = self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES
        prediction = self.models[self.recommended_model].predict(latest[feature_columns])
        result_columns = ["Institution_Name", "Year", "GSS_Code", "Data_Source"]
        result_columns = [column for column in result_columns if column in latest.columns]
        result = latest[result_columns].copy()
        result["Predicted_Enrollment"] = np.maximum(0, prediction)
        return result.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admissions", type=Path, help="Path to University Admissions.xls")
    parser.add_argument("--charter", type=Path, help="Path to University Applications Charter.xlsx")
    args = parser.parse_args()

    model = UniversityEnrollmentModel(admissions_path=args.admissions, charter_path=args.charter)
    profile = model.profile()
    results = model.fit_and_evaluate()
    print("Dataset profile:")
    for name, value in profile.items():
        print(f"  {name}: {value}")
    print("\nLatest-year holdout metrics:")
    for model_name, metrics in results["holdout_metrics"].items():
        print(f"  {model_name}:")
        for metric, value in metrics.items():
            print(f"    {metric}: {value:.3f}")
    print(f"\nRecommended model: {results['recommended_model']}")
    print(results["recommendation"])
    print("\nNext-year example predictions:")
    print(model.predict_next_year().head(10).to_string(index=False))


if __name__ == "__main__":
    main()
