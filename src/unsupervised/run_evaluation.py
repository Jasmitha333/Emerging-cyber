import json
import pandas as pd

from src.config import PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR
from src.logging_config import get_logger
from src.unsupervised.evaluation import (
    evaluate_clustering,
    compare_anomaly_methods,
)

import joblib

logger = get_logger(__name__)

def main():
    feature_path = PROCESSED_DATA_DIR / "connection_features.parquet"
    anomaly_path = PROCESSED_DATA_DIR / "anomaly_results.parquet"
    clustering_path = PROCESSED_DATA_DIR / "clustering_results.parquet"
    model_path = MODELS_DIR / "clustering_models.joblib"

    required_files = [
        feature_path,
        anomaly_path,
        clustering_path,
        model_path,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file missing: {path}. Run the relevant pipeline first."
            )

    features = pd.read_parquet(feature_path)
    anomaly_results = pd.read_parquet(anomaly_path)
    clustering_results = pd.read_parquet(clustering_path)
    models = joblib.load(model_path)

    if not (
        len(features) == len(anomaly_results) == len(clustering_results)
    ):
        raise ValueError("Input files have mismatched row counts.")

    reduced = models["pca"].transform(
        models["scaler"].transform(features.to_numpy(dtype=float))
    )

    kmeans_metrics = evaluate_clustering(
        reduced,
        clustering_results["kmeans_cluster"],
    )

    dbscan_metrics = evaluate_clustering(
        reduced,
        clustering_results["dbscan_cluster"],
        exclude_noise=True,
    )

    comparison = compare_anomaly_methods(
        anomaly_results,
        clustering_results,
    )

    report = {
        "dataset": {
            "connections": len(features),
            "features": features.shape[1],
            "pca_components": int(models["pca"].n_components_),
            "pca_explained_variance": float(
                models["pca"].explained_variance_ratio_.sum()
            ),
        },
        "kmeans": kmeans_metrics,
        "dbscan": dbscan_metrics,
        "anomaly_comparison": comparison,
    }

    json_path = REPORTS_DIR / "evaluation_summary.json"
    csv_path = REPORTS_DIR / "model_evaluation.csv"

    json_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    pd.DataFrame([
        {"method": "K-Means", **kmeans_metrics},
        {"method": "DBSCAN", **dbscan_metrics},
    ]).to_csv(csv_path, index=False)

    print("\n" + "=" * 60)
    print("EMERGING CYBER - MODEL EVALUATION")
    print("=" * 60)

    print(f"\nConnections: {len(features)}")
    print(f"Features: {features.shape[1]}")

    for name, metrics in [
        ("K-MEANS", kmeans_metrics),
        ("DBSCAN (noise excluded from quality metrics)", dbscan_metrics),
    ]:
        print(f"\n{name}")
        print("-" * 45)
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.5f}")
            else:
                print(f"{key}: {value}")

    print("\nISOLATION FOREST vs DBSCAN")
    print("-" * 45)
    for key, value in comparison.items():
        print(f"{key}: {value}")

    print("\nSaved evaluation report:", json_path)
    print("Saved comparison table:", csv_path)

    print(
        "\nIMPORTANT: These are unsupervised structural metrics. "
        "They do not measure confirmed attack-detection accuracy."
    )

if __name__ == "__main__":
    main()

