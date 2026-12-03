import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE


def run_clustering(
    features: pd.DataFrame,
    n_clusters: int = 5,
    eps: float = 2.5,
    min_samples: int = 10,
) -> tuple[dict, pd.DataFrame]:
    """Run K-Means and DBSCAN on scaled, PCA-reduced features."""

    if not isinstance(features, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if features.empty:
        raise ValueError("Cannot cluster an empty feature matrix.")

    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("All features must be numeric.")

    values = features.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Features contain missing or infinite values.")

    if not isinstance(n_clusters, int) or isinstance(n_clusters, bool) or not 2 <= n_clusters <= len(features):
        raise ValueError("n_clusters must be between 2 and the number of rows.")

    if not isinstance(eps, (int, float)) or isinstance(eps, bool) or eps <= 0:
        raise ValueError("eps must be a positive number.")

    if not isinstance(min_samples, int) or isinstance(min_samples, bool) or min_samples < 1:
        raise ValueError("min_samples must be a positive integer.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(values)

    pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
    reduced = pca.fit_transform(scaled)

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init=10,
    )
    kmeans_labels = kmeans.fit_predict(reduced)

    dbscan = DBSCAN(
        eps=float(eps),
        min_samples=min_samples,
    )
    dbscan_labels = dbscan.fit_predict(reduced)

    results = pd.DataFrame(
        {
            "kmeans_cluster": kmeans_labels,
            "dbscan_cluster": dbscan_labels,
            "is_dbscan_noise": dbscan_labels == -1,
        },
        index=features.index,
    )

    models = {
        "scaler": scaler,
        "pca": pca,
        "kmeans": kmeans,
        "dbscan": dbscan,
    }

    return models, results
