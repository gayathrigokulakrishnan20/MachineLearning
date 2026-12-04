"""Estimate order return risk from Superstore Sales.xls.

The workbook has an Orders sheet with multiple product lines per order and a
Returns sheet listing returned Order IDs. This class aggregates product lines
to one row per order, labels matched IDs as returned, and compares a majority
baseline, Logistic Regression, and Random Forest with a chronological holdout.

Post-order fields such as Profit and Ship Date are excluded from features to
avoid information leakage. Return IDs missing from the Orders sheet are
reported and excluded because their predictor fields are unavailable.

Default input: ``../Superstore Sales.xls`` relative to this script.

Requirements: pandas, numpy, scikit-learn, xlrd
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
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class SuperstoreReturnRiskModel:
    """Prepare orders, evaluate classifiers, and score new orders for return risk."""

    NUMERIC_FEATURES = [
        "OrderYear",
        "OrderMonth",
        "OrderDayOfWeek",
        "LineCount",
        "QuantityTotal",
        "SalesTotal",
        "DiscountMean",
        "DiscountMax",
        "ShippingCostTotal",
        "ProductCount",
        "CategoryCount",
        "SubcategoryCount",
    ]
    CATEGORICAL_FEATURES = [
        "OrderPriority",
        "ShipMode",
        "Region",
        "CustomerSegment",
        "ProductCategory",
        "ProductSubcategory",
        "ProductContainer",
    ]
    LABELS = [0, 1]  # 0 = not listed as returned, 1 = returned
    ORDER_COLUMNS = {
        "Order ID", "Order Date", "Order Priority", "Order Quantity", "Sales",
        "Discount", "Ship Mode", "Shipping Cost", "Region", "Customer Segment",
        "Product Category", "Product Sub-Category", "Product Name", "Product Container",
    }

    def __init__(
        self,
        workbook_path: Optional[str | Path] = None,
        test_fraction: float = 0.20,
        random_state: int = 42,
    ) -> None:
        if not 0.10 <= test_fraction <= 0.40:
            raise ValueError("test_fraction must be between 0.10 and 0.40")
        self.workbook_path = Path(workbook_path) if workbook_path else (
            Path(__file__).resolve().parent / 'data' / 'Superstore Sales.xls'
        )
        self.test_fraction = test_fraction
        self.random_state = random_state
        self.order_lines: Optional[pd.DataFrame] = None
        self.returns: Optional[pd.DataFrame] = None
        self.orders: Optional[pd.DataFrame] = None
        self.return_ids: set[int] = set()
        self.unmatched_return_ids: list[int] = []
        self.models: dict[str, Pipeline] = {}
        self.results: dict[str, Any] = {}
        self.recommended_model: Optional[str] = None

    @staticmethod
    def _mode(values: pd.Series) -> str:
        cleaned = values.dropna().astype(str).str.strip()
        cleaned = cleaned.loc[cleaned.ne("")]
        modes = cleaned.mode()
        return str(modes.iloc[0]) if not modes.empty else "Unknown"

    def _aggregate_order_lines(self, lines: pd.DataFrame) -> pd.DataFrame:
        """Aggregate line data into a pre-order feature table."""
        frame = lines.copy()
        frame["Order ID"] = pd.to_numeric(frame["Order ID"], errors="coerce")
        if frame["Order ID"].isna().any():
            raise ValueError("Orders sheet contains invalid Order ID values.")
        frame["Order ID"] = frame["Order ID"].astype("int64")
        frame["Order Date"] = pd.to_datetime(frame["Order Date"], errors="coerce", dayfirst=True)
        if frame["Order Date"].isna().any():
            raise ValueError("Orders sheet contains invalid Order Date values.")
        for column in ("Order Quantity", "Sales", "Discount", "Shipping Cost"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            if frame[column].isna().any():
                raise ValueError(f"Orders sheet has invalid values in '{column}'.")

        for column in self.CATEGORICAL_FEATURES:
            source_column = {
                "OrderPriority": "Order Priority",
                "ShipMode": "Ship Mode",
                "CustomerSegment": "Customer Segment",
                "ProductCategory": "Product Category",
                "ProductSubcategory": "Product Sub-Category",
                "ProductContainer": "Product Container",
            }.get(column, column)
            frame[source_column] = frame[source_column].fillna("Unknown").astype(str).str.strip()

        def aggregate(group: pd.DataFrame) -> pd.Series:
            first_date = group["Order Date"].min()
            return pd.Series({
                "OrderDate": first_date,
                "OrderYear": int(first_date.year),
                "OrderMonth": int(first_date.month),
                "OrderDayOfWeek": int(first_date.dayofweek),
                "LineCount": int(len(group)),
                "QuantityTotal": float(group["Order Quantity"].sum()),
                "SalesTotal": float(group["Sales"].sum()),
                "DiscountMean": float(group["Discount"].mean()),
                "DiscountMax": float(group["Discount"].max()),
                "ShippingCostTotal": float(group["Shipping Cost"].sum()),
                "ProductCount": int(group["Product Name"].nunique(dropna=True)),
                "CategoryCount": int(group["Product Category"].nunique(dropna=True)),
                "SubcategoryCount": int(group["Product Sub-Category"].nunique(dropna=True)),
                "OrderPriority": self._mode(group["Order Priority"]),
                "ShipMode": self._mode(group["Ship Mode"]),
                "Region": self._mode(group["Region"]),
                "CustomerSegment": self._mode(group["Customer Segment"]),
                "ProductCategory": self._mode(group["Product Category"]),
                "ProductSubcategory": self._mode(group["Product Sub-Category"]),
                "ProductContainer": self._mode(group["Product Container"]),
            })

        return frame.groupby("Order ID", sort=False).apply(aggregate, include_groups=False).reset_index()

    def load_data(self) -> pd.DataFrame:
        """Load Orders and Returns sheets; build an order-level labeled dataset."""
        if not self.workbook_path.is_file():
            raise FileNotFoundError(f"Workbook not found: {self.workbook_path}")
        try:
            with pd.ExcelFile(self.workbook_path) as workbook:
                required_sheets = {"Orders", "Returns"}
                absent = required_sheets.difference(workbook.sheet_names)
                if absent:
                    raise ValueError("Workbook is missing sheets: " + ", ".join(sorted(absent)))
                lines = pd.read_excel(workbook, sheet_name="Orders")
                returns = pd.read_excel(workbook, sheet_name="Returns")
        except ImportError as exc:
            raise RuntimeError("Reading .xls files requires xlrd in the active Python environment.") from exc

        lines.columns = [str(column).strip() for column in lines.columns]
        returns.columns = [str(column).strip() for column in returns.columns]
        missing = sorted(self.ORDER_COLUMNS.difference(lines.columns))
        if missing:
            raise ValueError("Orders sheet is missing columns: " + ", ".join(missing))
        if not {"Order ID", "Status"}.issubset(returns.columns):
            raise ValueError("Returns sheet must have Order ID and Status columns.")
        if lines.empty:
            raise ValueError("Orders sheet has no order lines.")

        return_ids_numeric = pd.to_numeric(returns["Order ID"], errors="coerce")
        if return_ids_numeric.isna().any():
            raise ValueError("Returns sheet contains invalid Order ID values.")
        return_ids = set(return_ids_numeric.astype("int64").tolist())
        order_ids = set(pd.to_numeric(lines["Order ID"], errors="coerce").dropna().astype("int64").tolist())
        unmatched = sorted(return_ids.difference(order_ids))

        orders = self._aggregate_order_lines(lines)
        orders["Returned"] = orders["Order ID"].isin(return_ids).astype(int)
        if orders["Returned"].nunique() < 2:
            raise ValueError("The matched order records do not contain both returned and non-returned labels.")

        self.order_lines = lines
        self.returns = returns
        self.orders = orders.sort_values("OrderDate").reset_index(drop=True)
        self.return_ids = return_ids
        self.unmatched_return_ids = unmatched
        self.models = {}
        self.results = {}
        self.recommended_model = None
        return self.orders.copy()

    def profile(self) -> dict[str, Any]:
        """Summarize line counts, unique orders, return labels, and date coverage."""
        if self.orders is None:
            self.load_data()
        assert self.orders is not None and self.order_lines is not None and self.returns is not None
        return {
            "workbook": str(self.workbook_path),
            "order_lines": int(len(self.order_lines)),
            "unique_orders": int(len(self.orders)),
            "returned_orders_matched": int(self.orders["Returned"].sum()),
            "not_returned_orders": int(self.orders["Returned"].eq(0).sum()),
            "returned_order_rate_percent": float(self.orders["Returned"].mean() * 100),
            "return_ids_without_order_data": int(len(self.unmatched_return_ids)),
            "order_date_start": self.orders["OrderDate"].min().date().isoformat(),
            "order_date_end": self.orders["OrderDate"].max().date().isoformat(),
        }

    def _new_pipeline(self, estimator: Any) -> Pipeline:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ])
        preprocessor = ColumnTransformer([
            ("numeric", numeric_pipeline, self.NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, self.CATEGORICAL_FEATURES),
        ])
        return Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])

    @classmethod
    def _metrics(cls, actual: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
        return {
            "accuracy": float(accuracy_score(actual, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
            "returned_precision": float(precision_score(actual, predicted, pos_label=1, zero_division=0)),
            "returned_recall": float(recall_score(actual, predicted, pos_label=1, zero_division=0)),
            "returned_f1": float(f1_score(actual, predicted, pos_label=1, zero_division=0)),
            "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
            "average_precision": float(average_precision_score(actual, probabilities)),
            "roc_auc": float(roc_auc_score(actual, probabilities)) if len(np.unique(actual)) == 2 else float("nan"),
            "confusion_matrix": confusion_matrix(actual, predicted, labels=cls.LABELS).tolist(),
            "classification_report": classification_report(
                actual, predicted, labels=cls.LABELS, target_names=["Not Returned", "Returned"],
                zero_division=0, output_dict=True,
            ),
        }

    def fit_and_evaluate(self) -> dict[str, Any]:
        """Compare a majority baseline and two classifiers on later order dates."""
        if self.orders is None:
            self.load_data()
        assert self.orders is not None
        data = self.orders.sort_values("OrderDate").reset_index(drop=True)
        unique_dates = np.sort(data["OrderDate"].unique())
        if len(unique_dates) < 2:
            raise ValueError("At least two order dates are required for a chronological holdout.")
        test_date_count = max(1, int(np.ceil(len(unique_dates) * self.test_fraction)))
        test_start = pd.Timestamp(unique_dates[-test_date_count])
        train = data.loc[data["OrderDate"] < test_start]
        test = data.loc[data["OrderDate"] >= test_start]
        if train.empty or test.empty:
            raise ValueError("Chronological split produced an empty train or test set.")
        if train["Returned"].nunique() < 2 or test["Returned"].nunique() < 2:
            raise ValueError("Train and test periods must each contain returned and non-returned orders.")

        features = self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES
        X_train, y_train = train[features], train["Returned"]
        X_test, y_test = test[features], test["Returned"].to_numpy()
        candidates = {
            "Majority baseline": self._new_pipeline(DummyClassifier(strategy="most_frequent")),
            "Logistic Regression": self._new_pipeline(LogisticRegression(
                max_iter=3000, class_weight="balanced", random_state=self.random_state,
            )),
            "Random Forest": self._new_pipeline(RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                random_state=self.random_state,
                n_jobs=-1,
            )),
        }
        holdout = {}
        for name, pipeline in candidates.items():
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            probabilities = pipeline.predict_proba(X_test)[:, list(pipeline.classes_).index(1)]
            holdout[name] = self._metrics(y_test, predictions, probabilities)

        self.recommended_model = max(holdout, key=lambda name: holdout[name]["average_precision"])
        self.models = candidates
        all_features = data[features]
        all_labels = data["Returned"]
        for pipeline in self.models.values():
            pipeline.fit(all_features, all_labels)
        self.results = {
            "train_orders": int(len(train)),
            "test_orders": int(len(test)),
            "train_end_date": train["OrderDate"].max().date().isoformat(),
            "test_start_date": test["OrderDate"].min().date().isoformat(),
            "test_end_date": test["OrderDate"].max().date().isoformat(),
            "holdout_metrics": holdout,
            "recommended_model": self.recommended_model,
            "recommendation": (
                f"{self.recommended_model} had the highest average precision on the chronological holdout. "
                "Because returned orders are the minority class, also review returned recall and precision "
                "before using any threshold operationally."
            ),
        }
        return self.results

    def predict_return_risk(self, order_lines: pd.DataFrame) -> pd.DataFrame:
        """Score new order-line rows and return order-level return probabilities."""
        if self.recommended_model is None:
            raise RuntimeError("Call fit_and_evaluate() before predict_return_risk().")
        missing = sorted(self.ORDER_COLUMNS.difference(order_lines.columns))
        if missing:
            raise ValueError("New order lines are missing columns: " + ", ".join(missing))
        order_features = self._aggregate_order_lines(order_lines)
        features = self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES
        pipeline = self.models[self.recommended_model]
        positive_index = list(pipeline.classes_).index(1)
        probability = pipeline.predict_proba(order_features[features])[:, positive_index]
        return pd.DataFrame({
            "Order ID": order_features["Order ID"],
            "Return Risk": probability,
            "Predicted Returned": pipeline.predict(order_features[features]),
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, help="Path to Superstore Sales.xls")
    parser.add_argument("--test-fraction", type=float, default=0.20)
    args = parser.parse_args()

    model = SuperstoreReturnRiskModel(workbook_path=args.workbook, test_fraction=args.test_fraction)
    print("Workbook profile:")
    for key, value in model.profile().items():
        print(f"  {key}: {value}")
    results = model.fit_and_evaluate()
    print("\nChronological holdout metrics:")
    for model_name, metrics in results["holdout_metrics"].items():
        print(f"  {model_name}:")
        for name in ("accuracy", "balanced_accuracy", "returned_precision", "returned_recall", "returned_f1", "macro_f1", "average_precision", "roc_auc"):
            print(f"    {name}: {metrics[name]:.4f}")
        print(f"    confusion_matrix (not returned, returned): {metrics['confusion_matrix']}")
    print(f"\nRecommended model: {results['recommended_model']}")
    print(results["recommendation"])


if __name__ == "__main__":
    main()
