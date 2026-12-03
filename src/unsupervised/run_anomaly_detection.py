import joblib
import pandas as pd

from src.config import PROCESSED_DATA_DIR, INTERIM_DATA_DIR, MODELS_DIR
from src.logging_config import get_logger
from src.unsupervised.anomaly_detection import train_isolation_forest

logger = get_logger(__name__)


def main():
    feature_path = PROCESSED_DATA_DIR / "connection_features.parquet"
    metadata_path = INTERIM_DATA_DIR / "connection_metadata.parquet"

    if not feature_path.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    features = pd.read_parquet(feature_path)
    metadata = pd.read_parquet(metadata_path)

    if len(features) != len(metadata):
        raise ValueError("Feature and metadata row counts do not match.")

    logger.info("Loaded %s network connections with %s features.",
                len(features), features.shape[1])

    model, results = train_isolation_forest(
        features,
        contamination="auto",
        n_estimators=300,
    )

    combined = pd.concat(
        [results, metadata.reset_index(drop=True)],
        axis=1,
    )

    results_path = PROCESSED_DATA_DIR / "anomaly_results.parquet"
    model_path = MODELS_DIR / "isolation_forest.joblib"

    combined.to_parquet(results_path, index=False)
    joblib.dump(model, model_path)

    anomaly_count = int(results["is_anomaly"].sum())
    anomaly_percentage = anomaly_count / len(results) * 100

    print("\n" + "=" * 55)
    print("ISOLATION FOREST - REAL DATA RESULTS")
    print("=" * 55)
    print(f"Total connections       : {len(features)}")
    print(f"Features used           : {features.shape[1]}")
    print(f"Connections flagged     : {anomaly_count}")
    print(f"Flagged percentage      : {anomaly_percentage:.2f}%")
    print(f"Normal connections      : {len(features) - anomaly_count}")
    print(f"Average anomaly score   : {results['anomaly_score'].mean():.5f}")
    print(f"Minimum anomaly score   : {results['anomaly_score'].min():.5f}")
    print(f"Maximum anomaly score   : {results['anomaly_score'].max():.5f}")

    print("\nTOP 10 MOST UNUSUAL CONNECTIONS")
    display_columns = [
        "anomaly_score",
        "anomaly_label",
        "id.orig_h",
        "id.orig_p",
        "id.resp_h",
        "id.resp_p",
        "proto",
        "duration",
        "orig_bytes",
        "resp_bytes",
    ]
    available_columns = [
        column for column in display_columns if column in combined.columns
    ]

    print(
        combined.nlargest(10, "anomaly_score")[available_columns]
        .to_string(index=False)
    )

    print("\nSaved results :", results_path)
    print("Saved model   :", model_path)
    print("\nNOTE: An anomaly is unusual behaviour, not proof of an attack.")


if __name__ == "__main__":
    main()
