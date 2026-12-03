import pandas as pd

from src.config import PROCESSED_DATA_DIR, INTERIM_DATA_DIR, REPORTS_DIR
from src.logging_config import get_logger
from src.qbee.engine import QBEEEngine

logger = get_logger(__name__)


def main():
    anomaly_path = PROCESSED_DATA_DIR / "anomaly_results.parquet"
    clustering_path = PROCESSED_DATA_DIR / "clustering_results.parquet"
    metadata_path = INTERIM_DATA_DIR / "connection_metadata.parquet"

    for path in (anomaly_path, clustering_path, metadata_path):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    anomaly_results = pd.read_parquet(anomaly_path)
    clustering_results = pd.read_parquet(clustering_path)
    metadata = pd.read_parquet(metadata_path)

    if not (
        len(anomaly_results) == len(clustering_results) == len(metadata)
    ):
        raise ValueError("Input files have mismatched row counts.")

    if "timestamp" not in metadata.columns:
        raise ValueError("Connection metadata must contain timestamp.")

    if "is_anomaly" not in anomaly_results.columns:
        raise ValueError("Anomaly results must contain is_anomaly.")

    if "kmeans_cluster" not in clustering_results.columns:
        raise ValueError("Clustering results must contain kmeans_cluster.")

    engine = QBEEEngine(
        min_observations=20,
        max_anomaly_rate=0.10,
        rolling_window=100,
        recovery_min_observations=20,
    )

    ordered = pd.DataFrame({
        "timestamp": metadata["timestamp"],
        "is_anomaly": anomaly_results["is_anomaly"].astype(bool),
        "kmeans_cluster": clustering_results["kmeans_cluster"],
    }).sort_values("timestamp", kind="stable")

    snapshots = []

    for row in ordered.itertuples(index=False):
        behavior_id = f"kmeans:{int(row.kmeans_cluster)}"

        snapshot = engine.process_observation(
            behavior_id=behavior_id,
            is_anomaly=bool(row.is_anomaly),
            timestamp=row.timestamp,
        )

        snapshots.append({
            "timestamp": row.timestamp,
            "is_anomaly": bool(row.is_anomaly),
            **snapshot,
        })

    observation_results = pd.DataFrame(snapshots)

    # Build exactly one current-state summary row per profile.
    summary_rows = []

    for behavior_id in engine.registry:
        summary_rows.append(engine.get_profile(behavior_id))

    summary = pd.DataFrame(summary_rows).drop(
        columns=["transition_history", "review_history"],
        errors="ignore",
    )

    transition_history = pd.DataFrame(
        engine.get_transition_history()
    )

    review_rows = []

    for behavior_id, profile in engine.registry.items():
        for review in profile["review_history"]:
            review_rows.append({
                "behavior_id": behavior_id,
                **review,
            })

    review_history = pd.DataFrame(review_rows)

    result_path = PROCESSED_DATA_DIR / "qbee_observation_results.parquet"
    registry_path = REPORTS_DIR / "qbee_registry.json"
    summary_path = REPORTS_DIR / "qbee_summary.csv"
    transition_path = REPORTS_DIR / "qbee_transition_history.csv"
    review_path = REPORTS_DIR / "qbee_review_history.csv"

    observation_results.to_parquet(result_path, index=False)
    engine.save_registry(registry_path)
    summary.to_csv(summary_path, index=False)
    transition_history.to_csv(transition_path, index=False)
    review_history.to_csv(review_path, index=False)

    print("\n" + "=" * 65)
    print("QBEE V2 - BEHAVIOUR EVOLUTION REPORT")
    print("=" * 65)

    print("\nTotal behaviour profiles:", len(engine.registry))
    print("Total observations:", len(observation_results))

    print("\nCurrent behaviour states:")

    for state in ("candidate", "isolated", "trusted"):
        count = sum(
            profile["status"] == state
            for profile in engine.registry.values()
        )
        print(f"{state.capitalize():12}: {count}")

    review_count = int(summary["eligible_for_review"].sum())

    print("\nProfiles eligible for human review:", review_count)

    print("\nBehaviour profile summary:")

    display_columns = [
        "behavior_id",
        "status",
        "version",
        "observations",
        "anomaly_rate",
        "rolling_anomaly_rate",
        "eligible_for_review",
    ]

    print(summary[display_columns].to_string(index=False))

    print("\nTotal state transitions:", len(transition_history))
    print("Total human review actions:", len(review_history))

    print("\nSaved observation results:", result_path)
    print("Saved registry:", registry_path)
    print("Saved summary:", summary_path)
    print("Saved transition history:", transition_path)
    print("Saved review history:", review_path)

    print(
        "\nNOTE: This is a historical replay using existing batch clusters. "
        "Recovery returns profiles to candidate only. "
        "Trusted promotion always requires human approval."
    )


if __name__ == "__main__":
    main()
