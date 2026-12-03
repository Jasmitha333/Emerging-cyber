import numpy as np
import pandas as pd
import pytest

from src.unsupervised.clustering import run_clustering


@pytest.fixture
def sample_features():
    rng = np.random.default_rng(42)
    group_a = rng.normal(0, 0.5, (50, 4))
    group_b = rng.normal(5, 0.5, (50, 4))
    return pd.DataFrame(
        np.vstack([group_a, group_b]),
        columns=["duration", "bytes", "packets", "ratio"],
    )


def test_clustering_runs_successfully(sample_features):
    models, results = run_clustering(sample_features)
    assert models["kmeans"] is not None
    assert models["dbscan"] is not None
    assert len(results) == len(sample_features)


def test_expected_result_columns(sample_features):
    _, results = run_clustering(sample_features)
    assert list(results.columns) == [
        "kmeans_cluster",
        "dbscan_cluster",
        "is_dbscan_noise",
    ]


def test_kmeans_cluster_count(sample_features):
    _, results = run_clustering(sample_features, n_clusters=5)
    assert results["kmeans_cluster"].nunique() == 5


def test_dbscan_noise_flag(sample_features):
    _, results = run_clustering(sample_features)
    expected = results["dbscan_cluster"] == -1
    assert results["is_dbscan_noise"].equals(expected)


def test_empty_dataframe_raises_error():
    with pytest.raises(ValueError, match="empty"):
        run_clustering(pd.DataFrame())


def test_non_numeric_features_raise_error():
    features = pd.DataFrame({"duration": [1, 2, 3], "protocol": ["tcp", "udp", "tcp"]})
    with pytest.raises(ValueError, match="numeric"):
        run_clustering(features)


def test_missing_values_raise_error():
    features = pd.DataFrame({"duration": [1.0, np.nan, 3.0]})
    with pytest.raises(ValueError, match="missing or infinite"):
        run_clustering(features)


def test_invalid_cluster_count_raises_error(sample_features):
    with pytest.raises(ValueError, match="n_clusters"):
        run_clustering(sample_features, n_clusters=1)


def test_invalid_eps_raises_error(sample_features):
    with pytest.raises(ValueError, match="eps"):
        run_clustering(sample_features, eps=0)


def test_invalid_min_samples_raises_error(sample_features):
    with pytest.raises(ValueError, match="min_samples"):
        run_clustering(sample_features, min_samples=0)
