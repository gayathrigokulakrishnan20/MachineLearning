"""Explore shopper groups in Student Survey.xls with K-Means clustering.

Despite the workbook's filename, its rows describe store visits and purchases:
respondent age, store attributes, payment type, item count, and spending by
product category. ``Total Amount of Purchases`` is the sum of category spend,
so predicting it from those categories would be a redundant supervised task.
This example instead uses K-Means to find exploratory shopper segments and
compares cluster counts with silhouette and Davies-Bouldin scores.

Default input: ``../Student Survey.xls`` relative to this script.

Requirements: pandas, numpy, scikit-learn, xlrd
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class StudentSurveySegmenter:
    """Clean survey data, compare K-Means cluster counts, and profile segments.

    The class does not claim that segments are real student types or predict
    academic outcomes. It finds groups with similar purchase patterns for
    exploratory analysis.

    Args:
        workbook_path: Path to ``Student Survey.xls``.
        min_clusters: Smallest cluster count evaluated.
        max_clusters: Largest cluster count evaluated.
        random_state: Seed for reproducible K-Means results.
    """

    NUMERIC_FEATURES = [
        "Age",
        "VideoGames",
        "Academic Books",
        "Toys",
        "OutDoor SportKits",
        "InDoor SportKits",
        "Gadgets",
        "NonAcademic Books",
        "Number of Items Purchased",
    ]
    CATEGORICAL_FEATURES = ["Store Location", "Store Setting", "Exchange"]
    SPENDING_COLUMNS = [
        "VideoGames",
        "Academic Books",
        "Toys",
        "OutDoor SportKits",
        "InDoor SportKits",
        "Gadgets",
        "NonAcademic Books",
    ]
    REQUIRED_COLUMNS = {
        "Survey ID", "Store Number", "Store Location", "Store Setting", "Age",
        "Exchange", "Survey Date", *SPENDING_COLUMNS,
        "Number of Items Purchased", "Total Amount of Purchases",
    }

    def __init__(
        self,
        workbook_path: Optional[str | Path] = None,
        min_clusters: int = 2,
        max_clusters: int = 6,
        random_state: int = 42,
    ) -> None:
        if min_clusters < 2:
            raise ValueError("min_clusters must be at least 2")
        if max_clusters < min_clusters:
            raise ValueError("max_clusters must be greater than or equal to min_clusters")
        default_path = Path(__file__).resolve().parent / 'data' / 'Student Survey.xls'
        self.workbook_path = Path(workbook_path) if workbook_path else default_path
        self.min_clusters = min_clusters
        self.max_clusters = max_clusters
        self.random_state = random_state
        self.data: Optional[pd.DataFrame] = None
        self.feature_matrix: Optional[np.ndarray] = None
        self.transformer: Optional[ColumnTransformer] = None
        self.model: Optional[KMeans] = None
        self.cluster_metrics: pd.DataFrame = pd.DataFrame()
        self.clustered_data: Optional[pd.DataFrame] = None

    def load_data(self) -> pd.DataFrame:
        """Read and validate the survey sheet from the legacy Excel workbook."""
        if not self.workbook_path.is_file():
            raise FileNotFoundError(f"Survey workbook not found: {self.workbook_path}")
        try:
            frame = pd.read_excel(self.workbook_path, sheet_name="Student Survey")
        except ImportError as exc:
            raise RuntimeError("Reading .xls files requires xlrd in the active Python environment.") from exc
        frame.columns = [str(column).strip() for column in frame.columns]
        missing = sorted(self.REQUIRED_COLUMNS.difference(frame.columns))
        if missing:
            raise ValueError("Survey sheet is missing required columns: " + ", ".join(missing))
        if frame.empty:
            raise ValueError("Student Survey sheet contains no survey rows.")

        frame = frame.copy()
        frame["Survey Date"] = pd.to_datetime(frame["Survey Date"], errors="coerce", dayfirst=True)
        if frame["Survey Date"].isna().any():
            raise ValueError(f"Found {int(frame['Survey Date'].isna().sum())} invalid survey dates.")
        numeric = [*self.NUMERIC_FEATURES, "Total Amount of Purchases"]
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            if frame[column].isna().any():
                raise ValueError(f"Column '{column}' contains missing or nonnumeric values.")
            if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
                raise ValueError(f"Column '{column}' contains infinite values.")
        if (frame[numeric] < 0).any().any():
            raise ValueError("Age, purchases, and spending amounts cannot be negative.")
        for column in self.CATEGORICAL_FEATURES:
            frame[column] = frame[column].fillna("Unknown").astype(str).str.strip()
        if frame["Survey ID"].duplicated().any():
            raise ValueError("Survey ID must be unique for each response.")

        category_sum = frame[self.SPENDING_COLUMNS].sum(axis=1)
        frame["Category Spend Sum"] = category_sum
        frame["Total Spend Difference"] = frame["Total Amount of Purchases"] - category_sum
        self.data = frame.sort_values("Survey Date").reset_index(drop=True)
        self.feature_matrix = None
        self.transformer = None
        self.model = None
        self.cluster_metrics = pd.DataFrame()
        self.clustered_data = None
        return self.data.copy()

    def profile(self) -> dict[str, Any]:
        """Summarize records, survey dates, respondent/store counts, and totals."""
        if self.data is None:
            self.load_data()
        assert self.data is not None
        frame = self.data
        return {
            "workbook": str(self.workbook_path),
            "survey_rows": int(len(frame)),
            "unique_stores": int(frame["Store Number"].nunique()),
            "store_locations": int(frame["Store Location"].nunique()),
            "store_settings": int(frame["Store Setting"].nunique()),
            "payment_types": sorted(frame["Exchange"].unique().tolist()),
            "survey_start": frame["Survey Date"].min().date().isoformat(),
            "survey_end": frame["Survey Date"].max().date().isoformat(),
            "mean_age": float(frame["Age"].mean()),
            "mean_items_purchased": float(frame["Number of Items Purchased"].mean()),
            "mean_total_purchase_amount": float(frame["Total Amount of Purchases"].mean()),
            "rows_total_matches_category_sum": int(np.isclose(
                frame["Total Amount of Purchases"], frame["Category Spend Sum"], atol=0.02
            ).sum()),
            "rows_with_total_difference_over_2_cents": int((frame["Total Spend Difference"].abs() > 0.02).sum()),
        }

    def _prepare_features(self) -> np.ndarray:
        if self.data is None:
            self.load_data()
        assert self.data is not None
        transformer = ColumnTransformer(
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
        matrix = transformer.fit_transform(self.data)
        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()
        self.transformer = transformer
        self.feature_matrix = np.asarray(matrix, dtype=float)
        return self.feature_matrix

    def fit_and_evaluate(self) -> pd.DataFrame:
        """Fit candidate clusterings and return quality metrics for each k."""
        matrix = self._prepare_features()
        n_samples = matrix.shape[0]
        if n_samples < self.min_clusters + 1:
            raise ValueError("Not enough survey rows to evaluate the requested cluster counts.")

        rows = []
        max_k = min(self.max_clusters, n_samples - 1)
        best_silhouette = -1.0
        best_model = None
        best_labels = None
        for k in range(self.min_clusters, max_k + 1):
            model = KMeans(n_clusters=k, n_init=20, random_state=self.random_state)
            labels = model.fit_predict(matrix)
            actual_clusters = len(np.unique(labels))
            if actual_clusters < 2 or actual_clusters >= n_samples:
                continue
            silhouette = float(silhouette_score(matrix, labels))
            db_score = float(davies_bouldin_score(matrix, labels))
            rows.append({
                "clusters": k,
                "silhouette_score": silhouette,
                "davies_bouldin_score": db_score,
                "inertia": float(model.inertia_),
                "smallest_cluster": int(pd.Series(labels).value_counts().min()),
            })
            if silhouette > best_silhouette:
                best_silhouette = silhouette
                best_model = model
                best_labels = labels
        if best_model is None or best_labels is None:
            raise RuntimeError("No valid K-Means solution was produced for the requested k range.")

        self.cluster_metrics = pd.DataFrame(rows).sort_values("clusters").reset_index(drop=True)
        self.model = best_model
        assert self.data is not None
        self.clustered_data = self.data.copy()
        self.clustered_data["Cluster"] = best_labels
        return self.cluster_metrics.copy()

    def cluster_profiles(self) -> pd.DataFrame:
        """Describe each selected cluster in original units and categories."""
        if self.clustered_data is None:
            raise RuntimeError("Call fit_and_evaluate() before cluster_profiles().")
        frame = self.clustered_data
        summaries = []
        spend_columns = self.SPENDING_COLUMNS
        for cluster, group in frame.groupby("Cluster", sort=True):
            profile: dict[str, Any] = {
                "Cluster": int(cluster),
                "Respondents": int(len(group)),
                "Mean Age": float(group["Age"].mean()),
                "Mean Items Purchased": float(group["Number of Items Purchased"].mean()),
                "Mean Total Spend": float(group["Total Amount of Purchases"].mean()),
                "Most Common Store Setting": str(group["Store Setting"].mode().iloc[0]),
                "Most Common Exchange": str(group["Exchange"].mode().iloc[0]),
                "Highest Mean Spend Category": str(group[spend_columns].mean().idxmax()),
            }
            for column in spend_columns:
                profile[f"Mean {column}"] = float(group[column].mean())
            summaries.append(profile)
        return pd.DataFrame(summaries)

    def predict_cluster(self, survey_rows: pd.DataFrame) -> np.ndarray:
        """Assign new survey rows to the fitted clusters."""
        if self.model is None or self.transformer is None:
            raise RuntimeError("Call fit_and_evaluate() before predict_cluster().")
        required = self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES
        missing = [column for column in required if column not in survey_rows.columns]
        if missing:
            raise ValueError("New survey rows are missing fields: " + ", ".join(missing))
        transformed = self.transformer.transform(survey_rows)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        return self.model.predict(np.asarray(transformed, dtype=float))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, help="Path to Student Survey.xls")
    parser.add_argument("--min-clusters", type=int, default=2)
    parser.add_argument("--max-clusters", type=int, default=6)
    args = parser.parse_args()

    segmenter = StudentSurveySegmenter(
        workbook_path=args.workbook,
        min_clusters=args.min_clusters,
        max_clusters=args.max_clusters,
    )
    print("Survey profile:")
    for key, value in segmenter.profile().items():
        print(f"  {key}: {value}")
    print("\nK-Means cluster-count comparison:")
    print(segmenter.fit_and_evaluate().to_string(index=False))
    print("\nSelected cluster profiles:")
    print(segmenter.cluster_profiles().to_string(index=False))
    print("\nModel suggestion: use the K-Means solution with the highest silhouette score as an exploratory segmentation.")


if __name__ == "__main__":
    main()
