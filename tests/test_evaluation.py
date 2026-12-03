import numpy as np
import pandas as pd
import pytest

from src.unsupervised.evaluation import (
    evaluate_clustering,
    compare_anomaly_methods,
)

@pytest.fixture
def clustered_data():
    rng = np.random.default_rng(42)
    group_a = rng.normal(0, 0.4, (30, 3))
    group_b = rng.normal(5, 0.4, (30, 3))
    features = np.vstack([group_a, group_b])
    labels = np.array([0] * 30 + [1] * 30)
    return features, labels

def test_clustering_metrics_are_calculated(clustered_data):
    features, labels = clustered_data
    result = evaluate_clustering(features, labels)

    assert result["cluster_count"] == 2
    assert result["silhouette_score"] is not None
    assert result["davies_bouldin_score"] is not None
    assert result["calinski_harabasz_score"] is not None

def test_silhouette_score_is_in_valid_range(clustered_data):
    features, labels = clustered_data
    result = evaluate_clustering(features, labels)

    assert -1 <= result["silhouette_score"] <= 1

def test_dbscan_noise_is_excluded():
    rng = np.random.default_rng(42)
    features = np.vstack([
        rng.normal(0, 0.3, (20, 2)),
        rng.normal(5, 0.3, (20, 2)),
        [[20, 20], [25, 25]],
    ])
    labels = np.array([0] * 20 + [1] * 20 + [-1, -1])

    result = evaluate_clustering(features, labels, exclude_noise=True)

    assert result["noise_count"] == 2
    assert result["samples_evaluated"] == 40
    assert result["cluster_count"] == 2

def test_single_cluster_returns_none_metrics():
    features = np.random.default_rng(42).normal(size=(20, 3))
    labels = np.zeros(20, dtype=int)

    result = evaluate_clustering(features, labels)

    assert result["silhouette_score"] is None
    assert result["davies_bouldin_score"] is None
    assert result["calinski_harabasz_score"] is None

def test_empty_features_raise_error():
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_clustering(np.empty((0, 3)), [])

def test_mismatched_labels_raise_error():
    features = np.ones((5, 2))
    with pytest.raises(ValueError, match="equal lengths"):
        evaluate_clustering(features, [0, 1])

def test_non_finite_features_raise_error():
    features = np.array([[1, 2], [3, np.nan], [5, 6]])
    with pytest.raises(ValueError, match="missing or infinite"):
        evaluate_clustering(features, [0, 1, 1])

def test_anomaly_method_overlap():
    anomalies = pd.DataFrame({
        "is_anomaly": [True, True, False, False, True]
    })
    clusters = pd.DataFrame({
        "dbscan_cluster": [-1, 0, -1, 1, -1]
    })

    result = compare_anomaly_methods(anomalies, clusters)

    assert result["overlap_count"] == 2
    assert result["overlap_percentage_of_anomalies"] == pytest.approx(200 / 3)
    assert result["overlap_percentage_of_dbscan_noise"] == pytest.approx(200 / 3)

def test_missing_anomaly_column_raises_error():
    anomalies = pd.DataFrame({"score": [0.1, 0.2]})
    clusters = pd.DataFrame({"dbscan_cluster": [0, -1]})

    with pytest.raises(ValueError, match="is_anomaly"):
        compare_anomaly_methods(anomalies, clusters)

def test_mismatched_result_lengths_raise_error():
    anomalies = pd.DataFrame({"is_anomaly": [True, False]})
    clusters = pd.DataFrame({"dbscan_cluster": [0]})

    with pytest.raises(ValueError, match="row counts"):
        compare_anomaly_methods(anomalies, clusters)
