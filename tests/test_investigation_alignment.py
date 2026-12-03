import pandas as pd
import pytest

from src.ai_assistant.investigation_context import (
    enrich_qbee_observations,
)


def make_datasets():
    timestamps = pd.to_datetime([
        "2024-04-29 00:00:02",
        "2024-04-29 00:00:01",
        "2024-04-29 00:00:01",
        "2024-04-29 00:00:03",
    ], utc=True)

    metadata = pd.DataFrame({
        "timestamp": timestamps,
    })

    anomaly = pd.DataFrame({
        "timestamp": timestamps,
        "is_anomaly": [False, True, False, True],
        "anomaly_score": [0.1, 0.9, 0.2, 0.8],
        "anomaly_label": [1, -1, 1, -1],
    })

    clustering = pd.DataFrame({
        "kmeans_cluster": [1, 0, 2, 0],
        "dbscan_cluster": [3, -1, 1, -1],
        "is_dbscan_noise": [False, True, False, True],
    })

    aligned = pd.DataFrame({
        "timestamp": timestamps,
        "is_anomaly": anomaly["is_anomaly"],
        "kmeans_cluster": clustering["kmeans_cluster"],
    }).sort_values(
        "timestamp",
        kind="stable",
    ).reset_index(drop=True)

    qbee = pd.DataFrame({
        "timestamp": aligned["timestamp"],
        "is_anomaly": aligned["is_anomaly"],
        "behavior_id": (
            "kmeans:"
            + aligned["kmeans_cluster"].astype(str)
        ),
    })

    return qbee, anomaly, clustering, metadata


def test_enrichment_preserves_duplicate_timestamp_order():
    qbee, anomaly, clustering, metadata = make_datasets()

    result = enrich_qbee_observations(
        qbee,
        anomaly,
        clustering,
        metadata,
    )

    assert len(result) == 4
    assert result["anomaly_score"].notna().all()
    assert result["kmeans_cluster"].tolist() == [0, 2, 1, 0]
    assert result["dbscan_cluster"].tolist() == [-1, 1, 3, -1]
    assert result["is_dbscan_noise"].tolist() == [True, False, False, True]


def test_enrichment_rejects_mismatched_timestamps():
    qbee, anomaly, clustering, metadata = make_datasets()
    anomaly.loc[0, "timestamp"] = pd.Timestamp(
        "2024-04-30 00:00:00",
        tz="UTC",
    )

    with pytest.raises(ValueError, match="timestamps differ"):
        enrich_qbee_observations(
            qbee,
            anomaly,
            clustering,
            metadata,
        )


def test_enrichment_rejects_mismatched_kmeans_assignments():
    qbee, anomaly, clustering, metadata = make_datasets()
    qbee.loc[0, "behavior_id"] = "kmeans:99"

    with pytest.raises(ValueError, match="K-Means profiles"):
        enrich_qbee_observations(
            qbee,
            anomaly,
            clustering,
            metadata,
        )


def test_enrichment_rejects_unequal_dataset_lengths():
    qbee, anomaly, clustering, metadata = make_datasets()
    clustering = clustering.iloc[:-1].copy()

    with pytest.raises(ValueError, match="different row counts"):
        enrich_qbee_observations(
            qbee,
            anomaly,
            clustering,
            metadata,
        )
