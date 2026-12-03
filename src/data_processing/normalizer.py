from typing import Any

import pandas as pd

from src.logging_config import get_logger

logger = get_logger(__name__)

NUMERIC_COLUMNS = [
    "id.orig_p", "id.resp_p", "duration",
    "orig_bytes", "resp_bytes", "missed_bytes",
    "orig_pkts", "orig_ip_bytes", "resp_pkts",
    "resp_ip_bytes",
]

NON_NEGATIVE_COLUMNS = [
    "duration", "orig_bytes", "resp_bytes",
    "missed_bytes", "orig_pkts", "orig_ip_bytes",
    "resp_pkts", "resp_ip_bytes",
]

PORT_COLUMNS = ["id.orig_p", "id.resp_p"]
BOOLEAN_COLUMNS = ["local_orig", "local_resp"]


def _normalize_boolean(value: Any):
    if pd.isna(value):
        return pd.NA

    if isinstance(value, bool):
        return value

    normalized = str(value).strip().lower()

    if normalized in {"true", "t", "1"}:
        return True

    if normalized in {"false", "f", "0"}:
        return False

    return pd.NA


def normalize_conn_log(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Normalize a parsed Zeek connection-log DataFrame."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("Cannot normalize an empty DataFrame.")

    if "ts" not in dataframe.columns:
        raise ValueError("Required timestamp column 'ts' is missing.")

    if "proto" not in dataframe.columns:
        raise ValueError("Required protocol column 'proto' is missing.")

    result = dataframe.copy()
    original_count = len(result)

    unix_timestamps = pd.to_numeric(result["ts"], errors="coerce")

    result["timestamp"] = pd.to_datetime(
        unix_timestamps,
        unit="s",
        utc=True,
        errors="coerce",
    )

    result = result.drop(columns=["ts"])

    invalid_timestamps = int(result["timestamp"].isna().sum())

    if invalid_timestamps:
        logger.warning(
            "Removing %s records with invalid timestamps.",
            invalid_timestamps,
        )
        result = result.loc[result["timestamp"].notna()].copy()

    if result.empty:
        raise ValueError("No records remain after timestamp validation.")

    for column in NUMERIC_COLUMNS:
        if column in result.columns:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce",
            )

    for column in NON_NEGATIVE_COLUMNS:
        if column in result.columns:
            invalid_mask = result[column] < 0
            invalid_count = int(invalid_mask.sum())

            if invalid_count:
                logger.warning(
                    "Replacing %s negative values in %s with missing values.",
                    invalid_count,
                    column,
                )
                result.loc[invalid_mask, column] = float("nan")

    for column in PORT_COLUMNS:
        if column in result.columns:
            invalid_mask = (
                (result[column] < 0)
                | (result[column] > 65535)
            )
            invalid_count = int(invalid_mask.sum())

            if invalid_count:
                logger.warning(
                    "Replacing %s invalid port values in %s with missing values.",
                    invalid_count,
                    column,
                )
                result.loc[invalid_mask, column] = float("nan")

    for column in BOOLEAN_COLUMNS:
        if column in result.columns:
            result[column] = result[column].map(_normalize_boolean)

    for column in ["proto", "conn_state", "service", "history"]:
        if column in result.columns:
            result[column] = result[column].map(
                lambda value: (
                    str(value).strip().lower()
                    if pd.notna(value) and str(value).strip()
                    else "unknown"
                )
            )

    result = result.reset_index(drop=True)

    logger.info(
        "Normalized %s records. Removed %s invalid-timestamp records.",
        len(result),
        original_count - len(result),
    )

    return result


def create_data_quality_report(dataframe: pd.DataFrame) -> dict:
    """Create a compact data-quality report."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    timestamp_range = None

    if "timestamp" in dataframe.columns:
        valid_timestamps = dataframe["timestamp"].dropna()

        if not valid_timestamps.empty:
            timestamp_range = {
                "start": valid_timestamps.min().isoformat(),
                "end": valid_timestamps.max().isoformat(),
            }

    return {
        "total_records": len(dataframe),
        "total_columns": len(dataframe.columns),
        "duplicate_records": int(dataframe.duplicated().sum()),
        "missing_values": {
            column: int(count)
            for column, count in dataframe.isna().sum().items()
            if count > 0
        },
        "timestamp_range_utc": timestamp_range,
    }
