import json
from pathlib import Path

import pandas as pd


SAFE_EVIDENCE_COLUMNS = [
    "ts",
    "proto",
    "service",
    "duration",
    "orig_bytes",
    "resp_bytes",
    "orig_pkts",
    "resp_pkts",
    "conn_state",
    "anomaly_score",
    "anomaly_label",
    "kmeans_cluster",
    "dbscan_cluster",
]


def _clean_value(value):
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        value = value.item()

    if hasattr(value, "isoformat"):
        return value.isoformat()

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def _records_to_dicts(frame):
    return [
        {
            key: _clean_value(value)
            for key, value in row.items()
        }
        for row in frame.to_dict(orient="records")
    ]


def build_profile_investigation(
    summary_df: pd.DataFrame,
    observations_df: pd.DataFrame,
    behavior_id: str,
    top_n: int = 10,
    retriever=None,
) -> dict:

    if not behavior_id or not behavior_id.strip():
        raise ValueError("Behavior ID cannot be empty.")

    if top_n <= 0:
        raise ValueError("top_n must be positive.")

    required_columns = {
        "behavior_id",
        "status",
        "observations",
    }

    missing = required_columns - set(summary_df.columns)

    if missing:
        raise ValueError(
            f"Missing summary columns: {sorted(missing)}"
        )

    if "behavior_id" not in observations_df.columns:
        raise ValueError(
            "Observation data must contain behavior_id."
        )

    profile_rows = summary_df[
        summary_df["behavior_id"].astype(str) == behavior_id.strip()
    ]

    if profile_rows.empty:
        raise ValueError(
            f"Behaviour profile not found: {behavior_id}"
        )

    if len(profile_rows) > 1:
        raise ValueError(
            f"Duplicate summary records for: {behavior_id}"
        )

    profile = _records_to_dicts(profile_rows)[0]

    profile_observations = observations_df[
        observations_df["behavior_id"].astype(str) == behavior_id.strip()
    ].copy()

    if profile_observations.empty:
        raise ValueError(
            f"No observations found for: {behavior_id}"
        )

    if len(profile_observations) != int(profile["observations"]):
        raise ValueError(
            "Profile observation count does not match observation data."
        )

    if "anomaly_score" in profile_observations.columns:
        profile_observations = profile_observations.sort_values(
            "anomaly_score",
            ascending=False,
        )

    available_columns = [
        column
        for column in SAFE_EVIDENCE_COLUMNS
        if column in profile_observations.columns
    ]

    if "is_anomaly" in profile_observations.columns:
        anomaly_rows = profile_observations[
            profile_observations["is_anomaly"].fillna(False).astype(bool)
        ]
    elif "anomaly_label" in profile_observations.columns:
        anomaly_rows = profile_observations[
            profile_observations["anomaly_label"] == -1
        ]
    else:
        raise ValueError(
            "Observation data must contain is_anomaly or anomaly_label."
        )

    selected_anomalies = anomaly_rows[
        available_columns
    ].head(top_n)

    cluster_distribution = {}

    if "dbscan_cluster" in profile_observations.columns:
        distribution = (
            profile_observations["dbscan_cluster"]
            .value_counts(dropna=False)
        )

        cluster_distribution = {
            str(_clean_value(cluster)): int(count)
            for cluster, count in distribution.items()
        }

    investigation_query = (
        f"Investigate network behaviour profile {behavior_id}. "
        f"State: {profile.get('status')}. "
        f"Observations: {len(profile_observations)}. "
        f"Anomaly rate: {profile.get('anomaly_rate')}. "
        "Explain unusual network patterns, anomaly detection, "
        "clustering and possible investigation approaches."
    )

    knowledge_evidence = []

    if retriever is not None:
        knowledge_evidence = retriever.retrieve(
            investigation_query,
            top_k=5,
        )

    return {
        "behavior_id": behavior_id,
        "profile": profile,
        "observation_count": len(profile_observations),
        "anomaly_count": len(anomaly_rows),
        "anomaly_examples": _records_to_dicts(selected_anomalies),
        "dbscan_cluster_distribution": cluster_distribution,
        "knowledge_evidence": knowledge_evidence,
        "interpretation_warning": (
            "Anomaly scores and clustering results indicate "
            "statistical behaviour, not confirmed malicious activity."
        ),
        "data_boundary": (
            "IP addresses and unique connection identifiers "
            "are excluded from investigation evidence."
        ),
    }


def save_investigation(investigation: dict, output_path: str | Path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            investigation,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

def enrich_qbee_observations(
    qbee_df,
    anomaly_df,
    clustering_df,
    metadata_df,
):
    """Safely attach model and clustering evidence to QBEE observations."""

    import pandas as pd

    required = {
        "qbee": (qbee_df, {"timestamp", "is_anomaly", "behavior_id"}),
        "anomaly": (
            anomaly_df,
            {"timestamp", "is_anomaly", "anomaly_score", "anomaly_label"},
        ),
        "clustering": (
            clustering_df,
            {"kmeans_cluster", "dbscan_cluster", "is_dbscan_noise"},
        ),
        "metadata": (metadata_df, {"timestamp"}),
    }

    for name, (frame, columns) in required.items():
        missing = columns - set(frame.columns)
        if missing:
            raise ValueError(
                f"{name} data is missing required columns: {sorted(missing)}"
            )

    lengths = {
        len(qbee_df),
        len(anomaly_df),
        len(clustering_df),
        len(metadata_df),
    }

    if len(lengths) != 1:
        raise ValueError("Input datasets have different row counts.")

    metadata = metadata_df.reset_index(drop=True)
    anomaly = anomaly_df.reset_index(drop=True)
    clustering = clustering_df.reset_index(drop=True)
    qbee = qbee_df.reset_index(drop=True).copy()

    if not metadata["timestamp"].equals(anomaly["timestamp"]):
        raise ValueError(
            "Metadata and anomaly timestamps differ in original row order."
        )

    aligned = pd.DataFrame({
        "timestamp": metadata["timestamp"],
        "is_anomaly": anomaly["is_anomaly"].astype(bool),
        "anomaly_score": anomaly["anomaly_score"],
        "anomaly_label": anomaly["anomaly_label"],
        "kmeans_cluster": clustering["kmeans_cluster"],
        "dbscan_cluster": clustering["dbscan_cluster"],
        "is_dbscan_noise": clustering["is_dbscan_noise"].astype(bool),
    })

    aligned = aligned.sort_values(
        "timestamp",
        kind="stable",
    ).reset_index(drop=True)

    if not aligned["timestamp"].equals(qbee["timestamp"]):
        raise ValueError(
            "Reconstructed timestamps do not match QBEE ordering."
        )

    if not aligned["is_anomaly"].equals(
        qbee["is_anomaly"].astype(bool)
    ):
        raise ValueError(
            "Reconstructed anomaly flags do not match QBEE."
        )

    expected_ids = (
        "kmeans:"
        + aligned["kmeans_cluster"].astype(int).astype(str)
    )

    if not expected_ids.equals(qbee["behavior_id"]):
        raise ValueError(
            "Reconstructed K-Means profiles do not match QBEE."
        )

    evidence_columns = [
        "anomaly_score",
        "anomaly_label",
        "kmeans_cluster",
        "dbscan_cluster",
        "is_dbscan_noise",
    ]

    for column in evidence_columns:
        qbee[column] = aligned[column].to_numpy()

    return qbee
