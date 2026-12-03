import argparse
import re

import pandas as pd

from src.ai_assistant.investigation_context import (
    build_profile_investigation,
    enrich_qbee_observations,
    save_investigation,
)
from src.ai_assistant.retriever import KnowledgeRetriever
from src.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    INTERIM_DATA_DIR,
)


def main():
    parser = argparse.ArgumentParser(
        description="Investigate an Emerging Cyber behaviour profile."
    )

    parser.add_argument(
        "--behavior-id",
        required=True,
        help="Profile ID, for example kmeans:0",
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of anomalous connections to include.",
    )

    args = parser.parse_args()

    if args.top_n <= 0:
        parser.error("--top-n must be positive.")

    paths = {
        "summary": REPORTS_DIR / "qbee_summary.csv",
        "qbee": PROCESSED_DATA_DIR / "qbee_observation_results.parquet",
        "anomaly": PROCESSED_DATA_DIR / "anomaly_results.parquet",
        "clustering": PROCESSED_DATA_DIR / "clustering_results.parquet",
        "metadata": INTERIM_DATA_DIR / "connection_metadata.parquet",
    }

    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Required {name} file not found: {path}"
            )

    summary_df = pd.read_csv(paths["summary"])

    qbee_df = pd.read_parquet(paths["qbee"])
    anomaly_df = pd.read_parquet(paths["anomaly"])
    clustering_df = pd.read_parquet(paths["clustering"])
    metadata_df = pd.read_parquet(paths["metadata"])

    print("Validating and aligning investigation evidence...")

    observations_df = enrich_qbee_observations(
        qbee_df=qbee_df,
        anomaly_df=anomaly_df,
        clustering_df=clustering_df,
        metadata_df=metadata_df,
    )

    print(
        f"Verified and enriched {len(observations_df)} observations."
    )

    retriever = None
    index_directory = MODELS_DIR / "knowledge_base"

    faiss_file = index_directory / "knowledge_base.faiss"
    metadata_file = index_directory / "knowledge_metadata.json"

    if faiss_file.exists() and metadata_file.exists():
        print("Loading knowledge base...")
        retriever = KnowledgeRetriever.load(index_directory)
    else:
        print(
            "Knowledge base index not found. "
            "Continuing without retrieved knowledge."
        )

    investigation = build_profile_investigation(
        summary_df=summary_df,
        observations_df=observations_df,
        behavior_id=args.behavior_id,
        top_n=args.top_n,
        retriever=retriever,
    )

    safe_id = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        args.behavior_id,
    )

    output_path = REPORTS_DIR / f"investigation_{safe_id}.json"

    save_investigation(investigation, output_path)

    profile = investigation["profile"]

    print("\n" + "=" * 60)
    print("EMERGING CYBER - PROFILE INVESTIGATION")
    print("=" * 60)

    print(f"\nBehaviour ID          : {investigation['behavior_id']}")
    print(f"Current state         : {profile['status']}")
    print(f"Profile version       : {profile.get('version')}")
    print(f"Total observations    : {investigation['observation_count']}")
    print(f"Lifetime anomaly rate : {profile.get('anomaly_rate')}")
    print(f"Rolling anomaly rate  : {profile.get('rolling_anomaly_rate')}")
    print(f"Anomalous observations: {investigation['anomaly_count']}")

    print("\nEvidence enrichment:")
    print("Isolation Forest scores: available")
    print("K-Means assignments    : available")
    print("DBSCAN assignments     : available")
    print(
        "DBSCAN noise records   :",
        int(observations_df["is_dbscan_noise"].sum()),
    )

    print("\nDBSCAN cluster distribution:")
    print(investigation["dbscan_cluster_distribution"])

    print("\nRetrieved knowledge chunks:")
    print(len(investigation["knowledge_evidence"]))

    print("\nInterpretation warning:")
    print(investigation["interpretation_warning"])

    print("\nInvestigation saved to:")
    print(output_path.resolve())


if __name__ == "__main__":
    main()
