import pandas as pd
import pytest

from src.ai_assistant.investigation_context import (
    build_profile_investigation,
    save_investigation,
)


@pytest.fixture
def sample_summary():
    return pd.DataFrame([
        {
            "behavior_id": "kmeans:0",
            "status": "candidate",
            "version": 1,
            "observations": 3,
            "anomaly_rate": 0.33,
            "rolling_anomaly_rate": 0.33,
        }
    ])


@pytest.fixture
def sample_observations():
    return pd.DataFrame([
        {
            "behavior_id": "kmeans:0",
            "anomaly_score": 0.8,
            "anomaly_label": -1,
            "is_anomaly": True,
            "proto": "tcp",
            "duration": 20.0,
            "id.orig_h": "192.0.2.1",
            "uid": "C123",
            "dbscan_cluster": -1,
        },
        {
            "behavior_id": "kmeans:0",
            "anomaly_score": 0.2,
            "anomaly_label": 1,
            "is_anomaly": False,
            "proto": "udp",
            "duration": 1.0,
            "id.orig_h": "192.0.2.2",
            "uid": "C124",
            "dbscan_cluster": 0,
        },
        {
            "behavior_id": "kmeans:0",
            "anomaly_score": 0.6,
            "anomaly_label": -1,
            "is_anomaly": True,
            "proto": "tcp",
            "duration": 10.0,
            "id.orig_h": "192.0.2.3",
            "uid": "C125",
            "dbscan_cluster": -1,
        },
    ])


def test_build_profile_investigation(
    sample_summary,
    sample_observations,
):
    result = build_profile_investigation(
        sample_summary,
        sample_observations,
        "kmeans:0",
    )

    assert result["behavior_id"] == "kmeans:0"
    assert result["observation_count"] == 3
    assert result["anomaly_count"] == 2
    assert len(result["anomaly_examples"]) == 2
    assert result["profile"]["status"] == "candidate"


def test_sensitive_identifiers_excluded(
    sample_summary,
    sample_observations,
):
    result = build_profile_investigation(
        sample_summary,
        sample_observations,
        "kmeans:0",
    )

    for row in result["anomaly_examples"]:
        assert "uid" not in row
        assert "id.orig_h" not in row


def test_profile_not_found(
    sample_summary,
    sample_observations,
):
    with pytest.raises(ValueError, match="not found"):
        build_profile_investigation(
            sample_summary,
            sample_observations,
            "kmeans:99",
        )


def test_observation_count_mismatch(
    sample_summary,
    sample_observations,
):
    sample_summary.loc[0, "observations"] = 100

    with pytest.raises(ValueError, match="does not match"):
        build_profile_investigation(
            sample_summary,
            sample_observations,
            "kmeans:0",
        )


def test_invalid_top_n(
    sample_summary,
    sample_observations,
):
    with pytest.raises(ValueError):
        build_profile_investigation(
            sample_summary,
            sample_observations,
            "kmeans:0",
            top_n=0,
        )


def test_save_investigation(
    sample_summary,
    sample_observations,
    tmp_path,
):
    result = build_profile_investigation(
        sample_summary,
        sample_observations,
        "kmeans:0",
    )

    output = tmp_path / "investigation.json"

    save_investigation(result, output)

    assert output.exists()
    assert "kmeans:0" in output.read_text(encoding="utf-8")
