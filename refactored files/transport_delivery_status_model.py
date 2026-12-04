"""Predict transport delivery status from the Transport Corp workbook.

The model predicts ``DeliveryStatus`` (Early / OnTime / Late) from information
available before a trip is completed. It joins the Trips, Trucks, Shippers, and
Categories sheets. Actual delivery date/ETA, cost/revenue outcomes, actual loaded
miles, tolls, and TripCheckPoints are deliberately excluded to prevent target
leakage.

Default workbook: ``../Transport Corp.xlsx`` relative to this file.

Requirements: pandas, numpy, scikit-learn, openpyxl
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class TransportDeliveryStatusModel:
    """Profile trip data, compare classifiers, and predict delivery status.

    A chronological holdout reserves the latest trips by ShipDate for evaluation.
    The recommended classifier is selected by macro F1, which gives the smaller
    Late class more influence than plain accuracy does.

    Args:
        workbook_path: Path to ``Transport Corp.xlsx``.
        test_fraction: Fraction of chronologically latest trips used for testing.
        random_state: Seed used by the models.
    """

    TARGET = "DeliveryStatus"
    NUMERIC_FEATURES = [
        "EstimatedETA",
        "TotalMiles",
        "Capacity",
        "ShipYear",
        "ShipMonth",
        "ShipDayOfWeek",
    ]
    CATEGORICAL_FEATURES = [
        "Customer",
        "OriginCity",
        "OriginState",
        "DestinationCity",
        "DestinationState",
        "TripType",
        "ShipperName",
        "CategoryName",
        "TruckType",
    ]
    LABEL_ORDER = ["Early", "OnTime", "Late"]

    def __init__(
        self,
        workbook_path: Optional[str | Path] = None,
        test_fraction: float = 0.20,
        random_state: int = 42,
    ) -> None:
        if not 0.10 <= test_fraction <= 0.40:
            raise ValueError("test_fraction must be between 0.10 and 0.40")
        default_path = Path(__file__).resolve().parent / 'data' / 'Transport Corp.xlsx'
        self.workbook_path = Path(workbook_path) if workbook_path else default_path
        self.test_fraction = test_fraction
        self.random_state = random_state
        self.trips: Optional[pd.DataFrame] = None
        self.trucks: Optional[pd.DataFrame] = None
        self.shippers: Optional[pd.DataFrame] = None
        self.categories: Optional[pd.DataFrame] = None
        self.training_data: Optional[pd.DataFrame] = None
        self.models: dict[str, Pipeline] = {}
        self.metrics: dict[str, Any] = {}
        self.recommended_model: Optional[str] = None

    @staticmethod
    def _excel_dates(values: pd.Series, label: str) -> pd.Series:
        """Convert either Excel serial dates or already-parsed dates."""
        if pd.api.types.is_numeric_dtype(values):
            converted = pd.to_datetime(values, unit="D", origin="1899-12-30", errors="coerce")
        else:
            converted = pd.to_datetime(values, errors="coerce")
        if converted.isna().any():
            raise ValueError(f"{label} contains {int(converted.isna().sum())} invalid or missing dates.")
        return converted

    @staticmethod
    def _normalize_key(frame: pd.DataFrame, column: str) -> None:
        if column not in frame.columns:
            raise ValueError(f"Workbook sheet is missing join key '{column}'.")
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any():
            raise ValueError(f"Join key '{column}' contains missing or nonnumeric values.")

    def load_workbook(self) -> dict[str, pd.DataFrame]:
        """Load and validate the four modeling sheets from the workbook."""
        if not self.workbook_path.is_file():
            raise FileNotFoundError(f"Workbook not found: {self.workbook_path}")
        try:
            with pd.ExcelFile(self.workbook_path) as book:
                required_sheets = {"Trips", "Trucks", "Shippers", "Categories"}
                missing_sheets = required_sheets.difference(book.sheet_names)
                if missing_sheets:
                    raise ValueError("Workbook is missing sheets: " + ", ".join(sorted(missing_sheets)))
                trips = pd.read_excel(book, sheet_name="Trips")
                trucks = pd.read_excel(book, sheet_name="Trucks")
                shippers = pd.read_excel(book, sheet_name="Shippers")
                categories = pd.read_excel(book, sheet_name="Categories")
        except ImportError as exc:
            raise RuntimeError("Reading .xlsx files requires openpyxl. Install it in the project environment.") from exc

        # Drop the empty separator column in Trips and any other all-empty fields.
        trips = trips.dropna(axis=1, how="all").copy()
        for frame in (trips, trucks, shippers, categories):
            frame.columns = [str(column).strip() for column in frame.columns]

        required_trip_columns = {
            "LoadID", "Customer", "ShipDate", "OriginCity", "OriginState",
            "DestinationCity", "DestinationState", "EstimatedETA", "TotalMiles",
            "Capacity", "DeliveryStatus", "TripType", "ShipperID", "CategoryID", "TruckID",
        }
        required_truck_columns = {"Truck ID", "Truck Type"}
        required_shipper_columns = {"ShipperID", "CompanyName"}
        required_category_columns = {"CategoryID", "CategoryName"}
        for frame, required, label in (
            (trips, required_trip_columns, "Trips"),
            (trucks, required_truck_columns, "Trucks"),
            (shippers, required_shipper_columns, "Shippers"),
            (categories, required_category_columns, "Categories"),
        ):
            absent = sorted(required.difference(frame.columns))
            if absent:
                raise ValueError(f"{label} sheet is missing required columns: {', '.join(absent)}")
            if frame.empty:
                raise ValueError(f"{label} sheet is empty.")

        trips["ShipDate"] = self._excel_dates(trips["ShipDate"], "Trips.ShipDate")
        for frame, columns, label in (
            (trips, ["LoadID", "EstimatedETA", "TotalMiles", "Capacity", "ShipperID", "CategoryID", "TruckID"], "Trips"),
            (trucks, ["Truck ID"], "Trucks"),
            (shippers, ["ShipperID"], "Shippers"),
            (categories, ["CategoryID"], "Categories"),
        ):
            for column in columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")

        if trips[self.TARGET].isna().any():
            raise ValueError("Trips.DeliveryStatus contains missing values.")
        trips[self.TARGET] = trips[self.TARGET].astype(str).str.strip()
        unexpected = sorted(set(trips[self.TARGET].unique()) - set(self.LABEL_ORDER))
        if unexpected:
            raise ValueError(f"Unexpected DeliveryStatus labels: {unexpected}")
        if trips["LoadID"].duplicated().any():
            raise ValueError("Trips sheet contains duplicate LoadID values.")

        for frame, key, label in (
            (trucks, "Truck ID", "Trucks"),
            (shippers, "ShipperID", "Shippers"),
            (categories, "CategoryID", "Categories"),
        ):
            if frame[key].isna().any():
                raise ValueError(f"{label}.{key} contains missing or invalid values.")
            if frame[key].duplicated().any():
                raise ValueError(f"{label}.{key} must be unique for a many-to-one join.")

        self.trips = trips
        self.trucks = trucks
        self.shippers = shippers
        self.categories = categories
        self.training_data = None
        self.models = {}
        self.metrics = {}
        self.recommended_model = None
        return {"Trips": trips.copy(), "Trucks": trucks.copy(), "Shippers": shippers.copy(), "Categories": categories.copy()}

    def _build_training_data(self) -> pd.DataFrame:
        """Join planning-time features while excluding post-trip information."""
        if self.trips is None:
            self.load_workbook()
        assert self.trips is not None and self.trucks is not None
        assert self.shippers is not None and self.categories is not None

        trips = self.trips.copy()
        # Use a stable model vocabulary independent of non-feature operational fields.
        truck_fields = self.trucks[[
            "Truck ID", "Truck Type",
        ]].rename(columns={
            "Truck ID": "TruckID", "Truck Type": "TruckType",
        })
        trips = trips.merge(truck_fields, on="TruckID", how="left", validate="many_to_one", indicator="_truck_join")
        if trips["_truck_join"].ne("both").any():
            count = int(trips["_truck_join"].ne("both").sum())
            raise ValueError(f"{count} trip rows have no matching truck record.")
        trips = trips.drop(columns="_truck_join")

        shipper_fields = self.shippers[["ShipperID", "CompanyName"]].rename(columns={"CompanyName": "ShipperName"})
        trips = trips.merge(shipper_fields, on="ShipperID", how="left", validate="many_to_one", indicator="_shipper_join")
        if trips["_shipper_join"].ne("both").any():
            count = int(trips["_shipper_join"].ne("both").sum())
            raise ValueError(f"{count} trip rows have no matching shipper record.")
        trips = trips.drop(columns="_shipper_join")

        category_fields = self.categories[["CategoryID", "CategoryName"]]
        trips = trips.merge(category_fields, on="CategoryID", how="left", validate="many_to_one", indicator="_category_join")
        if trips["_category_join"].ne("both").any():
            count = int(trips["_category_join"].ne("both").sum())
            raise ValueError(f"{count} trip rows have no matching category record.")
        trips = trips.drop(columns="_category_join")

        trips["ShipYear"] = trips["ShipDate"].dt.year
        trips["ShipMonth"] = trips["ShipDate"].dt.month
        trips["ShipDayOfWeek"] = trips["ShipDate"].dt.dayofweek
        feature_columns = self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES
        for column in self.CATEGORICAL_FEATURES:
            trips[column] = trips[column].fillna("Unknown").astype(str).str.strip()
        trips[self.TARGET] = trips[self.TARGET].astype(str).str.strip()
        prepared = trips[["ShipDate", *feature_columns, self.TARGET]].copy()
        return prepared.sort_values(["ShipDate"]).reset_index(drop=True)

    def profile(self) -> dict[str, Any]:
        """Summarize workbook row counts, target balance, dates, and missingness."""
        if self.training_data is None:
            self.training_data = self._build_training_data()
        data = self.training_data
        return {
            "workbook": str(self.workbook_path),
            "trip_rows": int(len(data)),
            "truck_rows": int(len(self.trucks)) if self.trucks is not None else 0,
            "shipper_rows": int(len(self.shippers)) if self.shippers is not None else 0,
            "category_rows": int(len(self.categories)) if self.categories is not None else 0,
            "ship_date_start": data["ShipDate"].min().date().isoformat(),
            "ship_date_end": data["ShipDate"].max().date().isoformat(),
            "delivery_status_counts": {str(key): int(value) for key, value in data[self.TARGET].value_counts().items()},
            "missing_feature_values": {key: int(value) for key, value in data[self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES].isna().sum().items()},
            "excluded_after_trip_fields": ["DeliveryDate", "ActualETA", "LoadedMiles", "Cost", "Revenue", "TollCharges", "TripCheckPoints", "current truck odometer/maintenance and current driver compliance snapshots"],
        }

    def _new_pipeline(self, estimator: Any) -> Pipeline:
        preprocessing = ColumnTransformer(
            transformers=[
                ("numeric", Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]), self.NUMERIC_FEATURES),
                ("categorical", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                ]), self.CATEGORICAL_FEATURES),
            ],
            remainder="drop",
        )
        return Pipeline([("preprocessor", preprocessing), ("classifier", estimator)])

    @staticmethod
    def _score_model(actual: pd.Series, predicted: np.ndarray) -> dict[str, Any]:
        labels = TransportDeliveryStatusModel.LABEL_ORDER
        return {
            "accuracy": float(accuracy_score(actual, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
            "macro_precision": float(precision_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
            "classification_report": classification_report(
                actual, predicted, labels=labels, target_names=labels, zero_division=0, output_dict=True,
            ),
        }

    def fit_and_evaluate(self) -> dict[str, Any]:
        """Compare baseline, Logistic Regression, and Random Forest classifiers."""
        if self.training_data is None:
            self.training_data = self._build_training_data()
        data = self.training_data
        split_index = int(len(data) * (1 - self.test_fraction))
        if split_index < 1 or split_index >= len(data):
            raise ValueError("The chronological train/test split produced an empty partition.")
        train, test = data.iloc[:split_index], data.iloc[split_index:]
        if train[self.TARGET].nunique() < 2:
            raise ValueError("Training period contains fewer than two delivery-status classes.")
        X_train = train[self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES]
        y_train = train[self.TARGET]
        X_test = test[self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES]
        y_test = test[self.TARGET]

        candidates = {
            "Majority baseline": self._new_pipeline(DummyClassifier(strategy="most_frequent")),
            "Logistic Regression": self._new_pipeline(LogisticRegression(
                max_iter=3000, class_weight="balanced", random_state=self.random_state,
            )),
            "Random Forest": self._new_pipeline(RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=self.random_state,
                n_jobs=-1,
            )),
        }
        holdout_metrics = {}
        for name, pipeline in candidates.items():
            pipeline.fit(X_train, y_train)
            holdout_metrics[name] = self._score_model(y_test, pipeline.predict(X_test))

        self.recommended_model = max(
            holdout_metrics,
            key=lambda name: holdout_metrics[name]["macro_f1"],
        )
        final_X = data[self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES]
        final_y = data[self.TARGET]
        self.models = candidates
        for pipeline in self.models.values():
            pipeline.fit(final_X, final_y)

        self.metrics = {
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_end_date": train["ShipDate"].max().date().isoformat(),
            "test_start_date": test["ShipDate"].min().date().isoformat(),
            "test_end_date": test["ShipDate"].max().date().isoformat(),
            "holdout": holdout_metrics,
            "recommended_model": self.recommended_model,
            "recommendation": (
                f"{self.recommended_model} had the highest macro F1 on the latest-date holdout. "
                "Check the Late-class recall and compare against the majority baseline before deployment."
            ),
        }
        return self.metrics

    def predict_trips(self, new_trips: pd.DataFrame) -> pd.DataFrame:
        """Predict statuses for planning-time trip rows using the chosen model.

        ``new_trips`` must already contain the model feature columns listed in
        ``NUMERIC_FEATURES`` and ``CATEGORICAL_FEATURES`` (including the joined
        truck, shipper, and category features). Actual delivery fields are not
        accepted or used.
        """
        if self.recommended_model is None or not self.models:
            raise RuntimeError("Call fit_and_evaluate() before predict_trips().")
        required = self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES
        missing = [column for column in required if column not in new_trips.columns]
        if missing:
            raise ValueError("Prediction input is missing features: " + ", ".join(missing))
        features = new_trips[required].copy()
        for column in self.CATEGORICAL_FEATURES:
            features[column] = features[column].fillna("Unknown").astype(str).str.strip()
        predictions = self.models[self.recommended_model].predict(features)
        return pd.DataFrame({"Predicted DeliveryStatus": predictions}, index=new_trips.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, help="Path to Transport Corp.xlsx")
    parser.add_argument("--test-fraction", type=float, default=0.20)
    args = parser.parse_args()

    model = TransportDeliveryStatusModel(workbook_path=args.workbook, test_fraction=args.test_fraction)
    profile = model.profile()
    results = model.fit_and_evaluate()
    print("Workbook profile:")
    for name, value in profile.items():
        print(f"  {name}: {value}")
    print("\nChronological holdout metrics:")
    for model_name, metrics in results["holdout"].items():
        print(f"  {model_name}:")
        for metric in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1"):
            print(f"    {metric}: {metrics[metric]:.4f}")
        print(f"    confusion_matrix (Early, OnTime, Late): {metrics['confusion_matrix']}")
    print(f"\nRecommended model: {results['recommended_model']}")
    print(results["recommendation"])


if __name__ == "__main__":
    main()
