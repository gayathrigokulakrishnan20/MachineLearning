"""Agglomerative clustering exercise with the Iris dataset.

Install dependencies with: pip install numpy pandas matplotlib scipy scikit-learn

The model is fit on standardized four-dimensional features. PCA is used only
for the two-dimensional visualization; clustering on the PCA plot would discard
information from the other dimensions.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def main() -> None:
    # Load the built-in dataset so the exercise does not depend on a local CSV.
    iris = load_iris(as_frame=True)
    features = iris.data
    true_labels = iris.target

    print(f"Dataset shape: {features.shape}")
    print("Feature columns:", ", ".join(features.columns))
    print("\nFirst five rows:")
    print(features.head().to_string(index=False))

    # Standardize before using distance-based clustering.
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(features)

    # SciPy linkage creates a hierarchical tree for dendrogram visualization.
    # The tree must use the same scaled feature representation as the model.
    single_tree = linkage(x_scaled, method="single", metric="euclidean")
    complete_tree = linkage(x_scaled, method="complete", metric="euclidean")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    dendrogram(single_tree, ax=axes[0], no_labels=True, color_threshold=None)
    axes[0].set_title("Single linkage")
    axes[0].set_xlabel("Iris sample")
    axes[0].set_ylabel("Euclidean distance")

    dendrogram(complete_tree, ax=axes[1], no_labels=True, color_threshold=None)
    axes[1].set_title("Complete linkage")
    axes[1].set_xlabel("Iris sample")
    axes[1].set_ylabel("Euclidean distance")
    fig.suptitle("Hierarchical clustering dendrograms")
    fig.tight_layout()
    plt.show()

    # Fit AgglomerativeClustering on all four standardized features.
    # `metric` replaces the removed `affinity` parameter in current sklearn.
    model = AgglomerativeClustering(
        n_clusters=3,
        metric="euclidean",
        linkage="complete",
    )
    cluster_labels = model.fit_predict(x_scaled)

    print("\nCluster sizes:")
    unique_clusters, counts = np.unique(cluster_labels, return_counts=True)
    for cluster_id, count in zip(unique_clusters, counts):
        print(f"  Cluster {cluster_id}: {count} samples")
    print(f"Silhouette score: {silhouette_score(x_scaled, cluster_labels):.3f}")
    print(
        "Adjusted Rand score vs. known Iris species (evaluation only): "
        f"{adjusted_rand_score(true_labels, cluster_labels):.3f}"
    )

    # PCA is only for display; it does not change the clustering above.
    x_2d = PCA(n_components=2).fit_transform(x_scaled)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cluster_plot = axes[0].scatter(
        x_2d[:, 0], x_2d[:, 1], c=cluster_labels, cmap="viridis", s=40
    )
    axes[0].set_title("Agglomerative clusters (PCA view)")
    axes[0].set_xlabel("Principal component 1")
    axes[0].set_ylabel("Principal component 2")
    fig.colorbar(cluster_plot, ax=axes[0], label="Cluster label")

    species_plot = axes[1].scatter(
        x_2d[:, 0], x_2d[:, 1], c=true_labels, cmap="viridis", s=40
    )
    axes[1].set_title("Known Iris species (comparison only)")
    axes[1].set_xlabel("Principal component 1")
    axes[1].set_ylabel("Principal component 2")
    fig.colorbar(species_plot, ax=axes[1], ticks=[0, 1, 2], label="Species")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
