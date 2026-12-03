import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest

from src.config import RANDOM_STATE


def train_isolation_forest(
    features: pd.DataFrame,
    contamination: str | float = "auto",
    n_estimators: int = 300,
) -> tuple[IsolationForest, pd.DataFrame]:
    """
    Train an Isolation Forest model and return anomaly scores.

    Predictions:
        -1 = anomaly according to the model
         1 = normal according to the model

    Higher anomaly_score values indicate more unusual observations.
    An anomaly does not necessarily mean malicious activity.
    """
    if not isinstance(features, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if features.empty:
        raise ValueError("Cannot train on an empty feature matrix.")

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in features.dtypes
    ):
        raise ValueError("All model features must be numeric.")

    values = features.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Feature matrix contains missing or infinite values."
        )

    if not isinstance(n_estimators, int) or isinstance(n_estimators, bool) or n_estimators < 1:
        raise ValueError("n_estimators must be a positive integer.")

    if contamination != "auto":
        if (
            not isinstance(contamination, (int, float))
            or isinstance(contamination, bool)
            or not 0 < contamination <= 0.5
        ):
            raise ValueError(
                "contamination must be 'auto' or a number in (0, 0.5]."
            )

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(features)
    predictions = model.predict(features)
    anomaly_scores = -model.decision_function(features)

    results = pd.DataFrame(
        {
            "anomaly_score": anomaly_scores,
            "anomaly_label": predictions,
            "is_anomaly": predictions == -1,
        },
        index=features.index,
    )

    return model, results
