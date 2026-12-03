import numpy as np
import pandas as pd

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

def evaluate_clustering(
    reduced_features: np.ndarray,
    labels,
    exclude_noise: bool = False,
) -> dict:
    """Calculate internal clustering metrics."""

    values = np.asarray(reduced_features, dtype=float)
    labels = np.asarray(labels)

    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("Features must be a non-empty 2D array.")

    if len(labels) != len(values):
        raise ValueError("Labels and feature rows must have equal lengths.")

    if not np.isfinite(values).all():
        raise ValueError("Features contain missing or infinite values.")

    noise_mask = labels == -1
    noise_count = int(noise_mask.sum())
    noise_percentage = noise_count / len(labels) * 100

    if exclude_noise:
        values = values[~noise_mask]
        labels = labels[~noise_mask]

    cluster_count = len(np.unique(labels))
    sample_count = len(labels)

    metrics = {
        "cluster_count": int(cluster_count),
        "samples_evaluated": int(sample_count),
        "noise_count": noise_count,
        "noise_percentage": float(noise_percentage),
        "silhouette_score": None,
        "davies_bouldin_score": None,
        "calinski_harabasz_score": None,
    }

    if sample_count < 3 or cluster_count < 2 or cluster_count >= sample_count:
        return metrics

    metrics["silhouette_score"] = float(
        silhouette_score(values, labels)
    )
    metrics["davies_bouldin_score"] = float(
        davies_bouldin_score(values, labels)
    )
    metrics["calinski_harabasz_score"] = float(
        calinski_harabasz_score(values, labels)
    )

    return metrics

def compare_anomaly_methods(
    anomaly_results: pd.DataFrame,
    clustering_results: pd.DataFrame,
) -> dict:
    """Compare Isolation Forest anomalies with DBSCAN noise points."""

    required_anomaly = {"is_anomaly"}
    required_clustering = {"dbscan_cluster"}

    if not required_anomaly.issubset(anomaly_results.columns):
        raise ValueError("Anomaly results must contain is_anomaly.")

    if not required_clustering.issubset(clustering_results.columns):
        raise ValueError("Clustering results must contain dbscan_cluster.")

    if len(anomaly_results) != len(clustering_results):
        raise ValueError("Anomaly and clustering row counts do not match.")

    anomaly_flags = anomaly_results["is_anomaly"].astype(bool).to_numpy()
    noise_flags = clustering_results["dbscan_cluster"].to_numpy() == -1

    anomaly_count = int(anomaly_flags.sum())
    noise_count = int(noise_flags.sum())
    overlap_count = int((anomaly_flags & noise_flags).sum())

    return {
        "total_connections": len(anomaly_flags),
        "isolation_forest_anomalies": anomaly_count,
        "dbscan_noise_points": noise_count,
        "overlap_count": overlap_count,
        "overlap_percentage_of_anomalies": (
            overlap_count / anomaly_count * 100 if anomaly_count else 0.0
        ),
        "overlap_percentage_of_dbscan_noise": (
            overlap_count / noise_count * 100 if noise_count else 0.0
        ),
    }
