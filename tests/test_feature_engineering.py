
import numpy as np
import pandas as pd
import pytest

from src.feature_engineering.connection_features import (
    engineer_connection_features,
    create_connection_metadata,
)


@pytest.fixture
def sample_connections():
    return pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2024-04-29 00:00:05",
            "2024-04-29 00:00:10",
            "2024-04-29 00:00:15",
        ], utc=True),

        "uid": ["abc", "def", "ghi"],
        "id.orig_h": ["192.0.2.1", "192.0.2.2", "192.0.2.3"],
        "id.orig_p": [50000, 1234, 443],
        "id.resp_h": ["198.51.100.1"] * 3,
        "id.resp_p": [80, 443, 22],

        "proto": ["tcp", "udp", "tcp"],
        "duration": [1.5, 2.0, np.nan],
        "orig_bytes": [100, 200, np.nan],
        "resp_bytes": [300, 400, np.nan],

        "orig_pkts": [2, 3, 1],
        "resp_pkts": [3, 4, 1],

        "missed_bytes": [0, 0, 0],
        "orig_ip_bytes": [120, 220, 60],
        "resp_ip_bytes": [320, 420, 60],

        "conn_state": ["SF", "REJ", "S0"],
        "service": ["http", "dns", "unknown"],
        "history": ["ShADadf", "Sr", "S"],
    })


def test_feature_matrix_preserves_record_count(sample_connections):
    features = engineer_connection_features(sample_connections)
    assert len(features) == len(sample_connections)


def test_feature_matrix_contains_only_numeric_values(sample_connections):
    features = engineer_connection_features(sample_connections)
    assert all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in features.dtypes
    )


def test_no_identifiers_or_timestamps_in_features(sample_connections):
    features = engineer_connection_features(sample_connections)

    forbidden = {
        "uid",
        "id.orig_h",
        "id.resp_h",
        "timestamp",
        "id.orig_p",
        "id.resp_p",
    }

    assert forbidden.isdisjoint(features.columns)


def test_feature_matrix_has_no_missing_or_infinite_values(sample_connections):
    features = engineer_connection_features(sample_connections)

    assert not features.isna().any().any()
    assert np.isfinite(features.to_numpy()).all()


def test_total_bytes_are_calculated_correctly(sample_connections):
    features = engineer_connection_features(sample_connections)

    assert features.loc[0, "total_bytes"] == 400
    assert features.loc[1, "total_bytes"] == 600


def test_total_packets_are_calculated_correctly(sample_connections):
    features = engineer_connection_features(sample_connections)

    assert features.loc[0, "total_packets"] == 5
    assert features.loc[1, "total_packets"] == 7


def test_missing_values_are_identified(sample_connections):
    features = engineer_connection_features(sample_connections)

    assert features.loc[2, "duration_missing"] == 1
    assert features.loc[2, "orig_bytes_missing"] == 1
    assert features.loc[2, "resp_bytes_missing"] == 1


def test_protocols_are_encoded(sample_connections):
    features = engineer_connection_features(sample_connections)

    assert features.loc[0, "proto_tcp"] == 1
    assert features.loc[1, "proto_udp"] == 1


def test_connection_states_are_encoded(sample_connections):
    features = engineer_connection_features(sample_connections)

    assert features.loc[0, "state_sf"] == 1
    assert features.loc[1, "state_rej"] == 1
    assert features.loc[2, "state_s0"] == 1


def test_destination_port_categories(sample_connections):
    features = engineer_connection_features(sample_connections)

    assert features.loc[0, "resp_port_well_known"] == 1
    assert features.loc[1, "resp_port_well_known"] == 1


def test_common_destination_ports_are_identified(sample_connections):
    features = engineer_connection_features(sample_connections)

    assert features.loc[0, "resp_port_80"] == 1
    assert features.loc[1, "resp_port_443"] == 1
    assert features.loc[2, "resp_port_22"] == 1


def test_history_flags_are_counted(sample_connections):
    features = engineer_connection_features(sample_connections)

    assert features.loc[0, "history_s_count"] == 1
    assert features.loc[0, "history_a_count"] == 2


def test_metadata_preserves_identifiers(sample_connections):
    metadata = create_connection_metadata(sample_connections)

    assert "uid" in metadata.columns
    assert "id.orig_h" in metadata.columns
    assert "id.resp_h" in metadata.columns
    assert "timestamp" in metadata.columns


def test_empty_dataframe_raises_error():
    with pytest.raises(ValueError, match="empty"):
        engineer_connection_features(pd.DataFrame())


def test_missing_required_columns_raises_error():
    dataframe = pd.DataFrame({"proto": ["tcp"]})

    with pytest.raises(ValueError, match="Missing required columns"):
        engineer_connection_features(dataframe)
