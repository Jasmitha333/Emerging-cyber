import pandas as pd
import pytest

from src.data_processing.normalizer import (
    normalize_conn_log,
    create_data_quality_report,
)


def sample_connections():
    return pd.DataFrame({
        "ts": [1714348805.5, 1714348810.5, 1714348820.5],
        "uid": ["abc", "def", "ghi"],
        "id.orig_h": ["192.0.2.1", "192.0.2.2", "192.0.2.3"],
        "id.orig_p": [1234, 5678, 99999],
        "id.resp_h": ["198.51.100.1"] * 3,
        "id.resp_p": [80, 443, 22],
        "proto": ["TCP", "UDP", " TCP "],
        "duration": [1.5, -2.0, 0.5],
        "orig_bytes": [100, 200, None],
        "resp_bytes": [300, 400, 500],
        "conn_state": ["SF", "REJ", None],
        "local_orig": [True, False, "T"],
        "local_resp": [False, True, "F"],
        "missed_bytes": [0, 0, 0],
        "history": ["ShADadf", "Sr", None],
        "orig_pkts": [2, 3, 4],
        "orig_ip_bytes": [120, 220, 520],
        "resp_pkts": [3, 4, 5],
        "resp_ip_bytes": [320, 420, 540],
        "service": [None, "http", "dns"],
    })


def test_timestamp_is_converted_to_utc():
    result = normalize_conn_log(sample_connections())
    assert "timestamp" in result.columns
    assert "ts" not in result.columns
    assert str(result["timestamp"].dtype) == "datetime64[ns, UTC]"


def test_protocol_is_standardized():
    result = normalize_conn_log(sample_connections())
    assert result["proto"].tolist() == ["tcp", "udp", "tcp"]


def test_negative_duration_becomes_missing():
    result = normalize_conn_log(sample_connections())
    assert pd.isna(result.loc[1, "duration"])


def test_invalid_port_becomes_missing():
    result = normalize_conn_log(sample_connections())
    assert pd.isna(result.loc[2, "id.orig_p"])


def test_boolean_values_are_normalized():
    result = normalize_conn_log(sample_connections())
    assert result["local_orig"].tolist() == [True, False, True]
    assert result["local_resp"].tolist() == [False, True, False]


def test_missing_connection_state_becomes_unknown():
    result = normalize_conn_log(sample_connections())
    assert result.loc[2, "conn_state"] == "unknown"


def test_invalid_timestamp_record_is_removed():
    dataframe = sample_connections()

    # Use object dtype so pandas allows an invalid string
    # to be inserted into the timestamp column.
    dataframe["ts"] = dataframe["ts"].astype("object")
    dataframe.loc[0, "ts"] = "invalid"

    result = normalize_conn_log(dataframe)

    assert len(result) == 2
    assert result["timestamp"].notna().all()


def test_identifiers_are_retained_as_metadata():
    result = normalize_conn_log(sample_connections())
    assert "uid" in result.columns
    assert "id.orig_h" in result.columns
    assert "id.resp_h" in result.columns


def test_empty_dataframe_raises_error():
    with pytest.raises(ValueError, match="empty"):
        normalize_conn_log(pd.DataFrame())


def test_quality_report():
    result = normalize_conn_log(sample_connections())
    report = create_data_quality_report(result)

    assert report["total_records"] == 3
    assert report["total_columns"] == len(result.columns)
    assert "timestamp_range_utc" in report
    assert isinstance(report["missing_values"], dict)
