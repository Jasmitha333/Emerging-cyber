
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["timestamp", "proto"]

METADATA_COLUMNS = [
    "uid",
    "id.orig_h",
    "id.orig_p",
    "id.resp_h",
    "id.resp_p",
    "timestamp",
]

NUMERIC_COLUMNS = [
    "duration",
    "orig_bytes",
    "resp_bytes",
    "missed_bytes",
    "orig_pkts",
    "resp_pkts",
    "orig_ip_bytes",
    "resp_ip_bytes",
]

PROTOCOLS = ["tcp", "udp", "icmp"]

CONNECTION_STATES = [
    "s0", "s1", "s2", "s3", "sf",
    "rej", "rsto", "rstr", "rstrh", "sh", "shr", "oth",
]

SERVICES = [
    "dns", "http", "https", "ssl", "ssh",
    "ftp", "smtp", "dhcp", "ntp", "smb",
    "unknown",
]

HISTORY_FLAGS = list("shadfrcgtwqixy")

COMMON_DESTINATION_PORTS = [
    21, 22, 23, 25, 53, 80, 110, 123,
    143, 443, 445, 993, 995, 3306,
    3389, 5432, 8080,
]


def _numeric_column(dataframe, column):
    """Return a numeric Series, using NaN for invalid values."""
    if column not in dataframe.columns:
        return pd.Series(np.nan, index=dataframe.index, dtype="float64")

    return pd.to_numeric(dataframe[column], errors="coerce")


def _categorical_column(dataframe, column):
    """Return a standardized categorical Series."""
    if column not in dataframe.columns:
        return pd.Series("unknown", index=dataframe.index, dtype="str")

    return (
        dataframe[column]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace("", "unknown")
    )


def engineer_connection_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Convert normalized Zeek connection records into numeric
    behavioural features suitable for unsupervised learning.

    Identifiers, IP addresses and timestamps are excluded.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("Cannot engineer features from an empty DataFrame.")

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    features = pd.DataFrame(index=dataframe.index)

    # 1. Numeric traffic measurements
    numeric = {
        column: _numeric_column(dataframe, column)
        for column in NUMERIC_COLUMNS
    }

    for column in NUMERIC_COLUMNS:
        numeric[column] = numeric[column].where(
            numeric[column] >= 0
        )

    # Preserve information about missing measurements.
    for column in ["duration", "orig_bytes", "resp_bytes"]:
        features[f"{column}_missing"] = (
            numeric[column].isna().astype(float)
        )

    # Use zero only as a model-input placeholder.
    # Missingness indicators preserve the original distinction.
    for column in NUMERIC_COLUMNS:
        numeric[column] = numeric[column].fillna(0)

    duration = numeric["duration"]
    orig_bytes = numeric["orig_bytes"]
    resp_bytes = numeric["resp_bytes"]
    orig_pkts = numeric["orig_pkts"]
    resp_pkts = numeric["resp_pkts"]

    total_bytes = orig_bytes + resp_bytes
    total_packets = orig_pkts + resp_pkts

    # 2. Volume and duration features
    features["duration_seconds"] = duration
    features["duration_log1p"] = np.log1p(duration)

    features["orig_bytes"] = orig_bytes
    features["resp_bytes"] = resp_bytes
    features["total_bytes"] = total_bytes
    features["total_bytes_log1p"] = np.log1p(total_bytes)

    features["orig_packets"] = orig_pkts
    features["resp_packets"] = resp_pkts
    features["total_packets"] = total_packets
    features["total_packets_log1p"] = np.log1p(total_packets)

    features["missed_bytes_log1p"] = np.log1p(
        numeric["missed_bytes"]
    )

    features["orig_ip_bytes"] = numeric["orig_ip_bytes"]
    features["resp_ip_bytes"] = numeric["resp_ip_bytes"]

    features["total_ip_bytes"] = (
        numeric["orig_ip_bytes"] + numeric["resp_ip_bytes"]
    )

    # 3. Directional traffic ratios
    features["orig_byte_share"] = (
        orig_bytes / (total_bytes + 1)
    )

    features["orig_packet_share"] = (
        orig_pkts / (total_packets + 1)
    )

    features["bytes_per_packet"] = (
        total_bytes / total_packets.replace(0, np.nan)
    ).fillna(0)

    # 4. Port behaviour categories
    for prefix, column in [
        ("orig", "id.orig_p"),
        ("resp", "id.resp_p"),
    ]:
        ports = _numeric_column(dataframe, column)

        features[f"{prefix}_port_missing"] = (
            ports.isna().astype(float)
        )

        features[f"{prefix}_port_well_known"] = (
            ports.between(0, 1023).fillna(False).astype(float)
        )

        features[f"{prefix}_port_registered"] = (
            ports.between(1024, 49151).fillna(False).astype(float)
        )

        features[f"{prefix}_port_dynamic"] = (
            ports.between(49152, 65535).fillna(False).astype(float)
        )

    destination_port = _numeric_column(
        dataframe, "id.resp_p"
    )

    for port in COMMON_DESTINATION_PORTS:
        features[f"resp_port_{port}"] = (
            destination_port.eq(port).fillna(False).astype(float)
        )

    # 5. Protocol indicators
    protocol = _categorical_column(dataframe, "proto")

    for value in PROTOCOLS:
        features[f"proto_{value}"] = (
            protocol.eq(value).astype(float)
        )

    features["proto_other"] = (
        ~protocol.isin(PROTOCOLS)
    ).astype(float)

    # 6. Connection-state indicators
    state = _categorical_column(dataframe, "conn_state")

    for value in CONNECTION_STATES:
        features[f"state_{value}"] = (
            state.eq(value).astype(float)
        )

    features["state_other"] = (
        ~state.isin(CONNECTION_STATES)
    ).astype(float)

    # 7. Application-service indicators
    service = _categorical_column(dataframe, "service")

    for value in SERVICES:
        features[f"service_{value}"] = (
            service.eq(value).astype(float)
        )

    features["service_other"] = (
        ~service.isin(SERVICES)
    ).astype(float)

    # 8. Zeek connection-history character counts
    history = _categorical_column(dataframe, "history")

    for flag in HISTORY_FLAGS:
        features[f"history_{flag}_count"] = (
            history.map(lambda value: value.count(flag)).astype(float)
        )

    # Final validation
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(0).astype("float64")

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Feature matrix contains non-finite values.")

    return features


def create_connection_metadata(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Preserve identifiers and timestamps separately from model features.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    available_columns = [
        column for column in METADATA_COLUMNS
        if column in dataframe.columns
    ]

    return dataframe[available_columns].copy()
