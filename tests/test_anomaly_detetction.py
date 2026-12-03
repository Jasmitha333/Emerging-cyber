
import numpy as np
import pandas as pd
import pytest

from src.unsupervised.anomaly_detection import (
    train_isolation_forest,
)


@pytest.fixture
def sample_features():
    rng = np.random.default_rng(42)

    normal_data = rng.normal(
        loc=0,
        scale=1,
        size=(100, 4),
    )

    unusual_data = np.array([
        [10, 10, 10, 10],
        [-10, -10, -10, -10],
    ])

    values = np.vstack([normal_data, unusual_data])

    return pd.DataFrame(
        values,
        columns=[
            "duration",
            "total_bytes",
            "total_packets",
            "traffic_ratio",
        ],
    )


def test_model_trains_successfully(sample_features):
    model, results = train_isolation_forest(sample_features)

    assert model is not None
    assert len(results) == len(sample_features)


def test_result_columns_exist(sample_features):
    _, results = train_isolation_forest(sample_features)

    assert list(results.columns) == [
        "anomaly_score",
        "anomaly_label",
        "is_anomaly",
    ]


def test_predictions_use_valid_labels(sample_features):
    _, results = train_isolation_forest(sample_features)

    assert set(results["anomaly_label"].unique()).issubset(
        {-1, 1}
    )


def test_anomaly_scores_are_finite(sample_features):
    _, results = train_isolation_forest(sample_features)

    assert np.isfinite(results["anomaly_score"]).all()


def test_anomaly_boolean_matches_prediction(sample_features):
    _, results = train_isolation_forest(sample_features)

    expected = results["anomaly_label"] == -1

    assert results["is_anomaly"].equals(expected)


def test_obvious_outliers_receive_higher_scores(sample_features):
    _, results = train_isolation_forest(
        sample_features,
        contamination=0.05,
    )

    normal_scores = results["anomaly_score"].iloc[:100]
    unusual_scores = results["anomaly_score"].iloc[100:]

    assert unusual_scores.mean() > normal_scores.mean()


def test_empty_features_raise_error():
    with pytest.raises(ValueError, match="empty"):
        train_isolation_forest(pd.DataFrame())


def test_non_numeric_features_raise_error():
    dataframe = pd.DataFrame({
        "duration": [1, 2, 3],
        "protocol": ["tcp", "udp", "tcp"],
    })

    with pytest.raises(ValueError, match="numeric"):
        train_isolation_forest(dataframe)


def test_missing_values_raise_error():
    dataframe = pd.DataFrame({
        "duration": [1.0, np.nan, 3.0],
    })

    with pytest.raises(ValueError, match="missing or infinite"):
        train_isolation_forest(dataframe)


def test_invalid_contamination_raises_error(sample_features):
    with pytest.raises(ValueError, match="contamination"):
        train_isolation_forest(
            sample_features,
            contamination=0.8,
        )


def test_invalid_estimator_count_raises_error(sample_features):
    with pytest.raises(ValueError, match="n_estimators"):
        train_isolation_forest(
            sample_features,
            n_estimators=0,
        )
