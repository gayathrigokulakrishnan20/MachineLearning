"""Facebook Live post clustering with K-means.

Put `live.csv` beside this script, then run:
    python "K_Means Quiz.py"

The CSV should contain the Facebook Live dataset fields, including `status_type`
and `status_published`. You can pass another CSV path with --csv.
Dependencies: pandas, numpy, matplotlib, scikit-learn
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


class LivePostKMeans:
    """Prepare Facebook Live post data, fit K-means, and report/plot results."""

    DROP_COLUMNS = {"status_id", "Column1", "Column2", "Column3", "Column4"}

    def __init__(self, csv_path: Path, n_clusters: int = 5, random_state: int = 42):
        self.csv_path = Path(csv_path)
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.data: pd.DataFrame | None = None
        self.features: pd.DataFrame | None = None
        self.scaled_features: np.ndarray | None = None
        self.scaler: StandardScaler | None = None
        self.model: KMeans | None = None
        self.cluster_labels: np.ndarray | None = None
        self.pca: PCA | None = None
        self.pca_features: np.ndarray | None = None

    def load_and_prepare(self) -> pd.DataFrame:
        """Load CSV, engineer date fields, and build numeric clustering inputs."""
        if not self.csv_path.is_file():
            raise FileNotFoundError(
                f"Could not find the input CSV: {self.csv_path}\n"
                "Place live.csv in the same folder as this script, or pass --csv PATH."
            )

        data = pd.read_csv(self.csv_path)
        if data.empty:
            raise ValueError(f"The CSV contains no rows: {self.csv_path}")
        if "status_type" not in data.columns:
            raise ValueError("Expected a 'status_type' column in live.csv.")

        data = data.drop(columns=[c for c in self.DROP_COLUMNS if c in data.columns])
        if "status_published" in data.columns:
            published = pd.to_datetime(data.pop("status_published"), errors="coerce")
            data["published_year"] = published.dt.year
            data["published_month"] = published.dt.month
            data["published_day"] = published.dt.day
            data["published_hour"] = published.dt.hour

        # Keep the category as one-hot features instead of assigning arbitrary
        # numeric codes (where e.g. video=1 and photo=2 would imply ordering).
        status_type = data.pop("status_type").astype("string").fillna("unknown")
        data = data.apply(pd.to_numeric, errors="coerce")
        data = data.dropna(axis=1, how="all")
        data = data.loc[:, data.nunique(dropna=True) > 1]
        data = data.fillna(data.median(numeric_only=True))
        data = data.fillna(0)
        type_features = pd.get_dummies(status_type, prefix="status_type", dtype=float)
        features = pd.concat([data.reset_index(drop=True), type_features.reset_index(drop=True)], axis=1)
        features = features.loc[:, features.nunique(dropna=False) > 1]

        if features.shape[1] == 0:
            raise ValueError("No usable feature columns remain after cleaning the CSV.")
        if len(features) < max(3, self.n_clusters):
            raise ValueError(
                f"Need at least {max(3, self.n_clusters)} rows for clustering; found {len(features)}."
            )
        self.data = pd.read_csv(self.csv_path)
        self.features = features.astype(float)
        return self.features

    def fit(self) -> "LivePostKMeans":
        """Standardize features and fit the requested K-means model."""
        if self.features is None:
            self.load_and_prepare()
        assert self.features is not None
        if self.n_clusters < 2 or self.n_clusters >= len(self.features):
            raise ValueError("n_clusters must be at least 2 and less than the row count.")

        self.scaler = StandardScaler()
        self.scaled_features = self.scaler.fit_transform(self.features)
        self.model = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
        self.cluster_labels = self.model.fit_predict(self.scaled_features)
        self.pca = PCA(n_components=2, random_state=self.random_state)
        self.pca_features = self.pca.fit_transform(self.scaled_features)
        return self

    def print_metrics(self) -> None:
        """Print cluster sizes, inertia, and silhouette score."""
        if self.model is None or self.cluster_labels is None or self.scaled_features is None:
            raise RuntimeError("Call fit() before requesting metrics.")
        counts = pd.Series(self.cluster_labels).value_counts().sort_index()
        print(f"Rows: {len(self.cluster_labels)}")
        print(f"Features used: {self.features.shape[1] if self.features is not None else 0}")
        print(f"Inertia: {self.model.inertia_:.2f}")
        print(f"Silhouette score: {silhouette_score(self.scaled_features, self.cluster_labels):.3f}")
        print("Cluster sizes:")
        for cluster_id, count in counts.items():
            print(f"  Cluster {cluster_id}: {count}")

    def plot_results(self, show: bool = True) -> None:
        """Plot post category counts, the elbow curve, and PCA cluster view."""
        if self.model is None or self.cluster_labels is None or self.pca_features is None:
            raise RuntimeError("Call fit() before plotting results.")
        assert self.data is not None
        assert self.scaled_features is not None
        assert self.pca is not None

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        self.data["status_type"].value_counts().plot.bar(ax=axes[0], color="#4267B2")
        axes[0].set(title="Post counts by status type", xlabel="Status type", ylabel="Count")
        axes[0].tick_params(axis="x", rotation=35)

        max_k = min(10, len(self.scaled_features) - 1)
        k_values = range(1, max_k + 1)
        inertias = [
            KMeans(n_clusters=k, n_init=10, random_state=self.random_state)
            .fit(self.scaled_features).inertia_
            for k in k_values
        ]
        axes[1].plot(list(k_values), inertias, marker="o")
        axes[1].axvline(self.n_clusters, color="red", linestyle="--", label=f"chosen k={self.n_clusters}")
        axes[1].set(title="Elbow method", xlabel="Number of clusters (k)", ylabel="Inertia")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        scatter = axes[2].scatter(
            self.pca_features[:, 0], self.pca_features[:, 1],
            c=self.cluster_labels, cmap="viridis", s=18, alpha=0.7,
        )
        centers_2d = self.pca.transform(self.model.cluster_centers_)
        axes[2].scatter(centers_2d[:, 0], centers_2d[:, 1], marker="X", s=180,
                        c="red", edgecolor="black", label="Centroids")
        axes[2].set(title="K-means clusters (PCA view)", xlabel="Principal component 1",
                    ylabel="Principal component 2")
        axes[2].legend()
        fig.colorbar(scatter, ax=axes[2], label="Cluster")
        fig.tight_layout()

        if show:
            plt.show()
        else:
            output_path = self.csv_path.parent / "kmeans_clustering_results.png"
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            print(f"Saved plots to {output_path}")
        plt.close(fig)

    def run(self, show: bool = True) -> "LivePostKMeans":
        self.load_and_prepare()
        self.fit()
        self.print_metrics()
        self.plot_results(show=show)
        return self


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster Facebook Live posts using K-means.")
    parser.add_argument(
        "--csv", type=Path, default=Path(__file__).resolve().with_name("live.csv"),
        help="CSV path (default: live.csv beside this script).",
    )
    parser.add_argument("--clusters", type=int, default=5, help="Number of clusters (default: 5).")
    parser.add_argument("--no-show", action="store_true", help="Save plot to PNG instead of opening a window.")
    args = parser.parse_args()
    LivePostKMeans(args.csv, n_clusters=args.clusters).run(show=not args.no_show)


if __name__ == "__main__":
    main()
