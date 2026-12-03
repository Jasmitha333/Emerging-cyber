import joblib
import pandas as pd

from src.config import PROCESSED_DATA_DIR, MODELS_DIR
from src.logging_config import get_logger
from src.unsupervised.clustering import run_clustering

logger = get_logger(__name__)


def main():
    feature_path = PROCESSED_DATA_DIR / "connection_features.parquet"

    if not feature_path.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_path}")

    features = pd.read_parquet(feature_path)

    logger.info(
        "Loaded %s connections with %s features.",
        len(features),
        features.shape[1],
    )

    models, results = run_clustering(
        features,
        n_clusters=5,
        eps=2.5,
        min_samples=10,
    )

    output_path = PROCESSED_DATA_DIR / "clustering_results.parquet"
    model_path = MODELS_DIR / "clustering_models.joblib"

    results.to_parquet(output_path, index=False)
    joblib.dump(models, model_path)

    print("\n" + "=" * 50)
    print("CLUSTERING RESULTS")
    print("=" * 50)

    print("\nK-Means cluster sizes:")
    print(results["kmeans_cluster"].value_counts().sort_index())

    print("\nDBSCAN cluster sizes (-1 means noise):")
    print(results["dbscan_cluster"].value_counts().sort_index())

    print("\nPCA components retained:", models["pca"].n_components_)
    print(
        "Explained variance:",
        f"{models['pca'].explained_variance_ratio_.sum():.2%}",
    )
    print("DBSCAN noise points:", int(results["is_dbscan_noise"].sum()))

    print("\nSaved results:", output_path)
    print("Saved models:", model_path)

    print(
        "\nNOTE: Clusters and noise points indicate statistical patterns, "
        "not confirmed malicious activity."
    )


if __name__ == "__main__":
    main()
