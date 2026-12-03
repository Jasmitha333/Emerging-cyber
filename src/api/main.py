from pathlib import Path
from functools import lru_cache
import json
import math

import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)

app = FastAPI(
    title="Emerging Cyber API",
    description=(
        "Unsupervised network behaviour analysis, "
        "anomaly investigation and QBEE monitoring API."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def read_parquet(filename):
    path = PROCESSED_DATA_DIR / filename

    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Required dataset is unavailable: {filename}",
        )

    return pd.read_parquet(path)


def read_qbee_summary():
    path = REPORTS_DIR / "qbee_summary.csv"

    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail="QBEE summary is not available.",
        )

    return pd.read_csv(path)


@app.get("/")
def root():
    return {
        "name": "Emerging Cyber",
        "description": "Unsupervised Cybersecurity Investigation Platform",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    required_files = {
        "anomaly_results": PROCESSED_DATA_DIR / "anomaly_results.parquet",
        "clustering_results": PROCESSED_DATA_DIR / "clustering_results.parquet",
        "qbee_observations": (
            PROCESSED_DATA_DIR / "qbee_observation_results.parquet"
        ),
        "qbee_summary": REPORTS_DIR / "qbee_summary.csv",
    }

    availability = {
        name: path.exists()
        for name, path in required_files.items()
    }

    return {
        "status": (
            "healthy"
            if all(availability.values())
            else "degraded"
        ),
        "datasets": availability,
    }


@app.get("/summary")
def summary():
    anomaly = read_parquet("anomaly_results.parquet")
    clustering = read_parquet("clustering_results.parquet")
    qbee = read_parquet("qbee_observation_results.parquet")
    profiles = read_qbee_summary()

    total = len(anomaly)
    anomaly_count = int(anomaly["is_anomaly"].astype(bool).sum())

    return json_safe({
        "total_connections": total,
        "anomalous_connections": anomaly_count,
        "normal_connections": total - anomaly_count,
        "anomaly_percentage": (
            round(anomaly_count / total * 100, 2)
            if total else 0
        ),
        "kmeans_clusters": int(
            clustering["kmeans_cluster"].nunique()
        ),
        "dbscan_clusters": int(
            clustering.loc[
                clustering["dbscan_cluster"] != -1,
                "dbscan_cluster",
            ].nunique()
        ),
        "dbscan_noise_records": int(
            clustering["is_dbscan_noise"].astype(bool).sum()
        ),
        "qbee_profiles": len(profiles),
        "qbee_observations": len(qbee),
        "qbee_states": (
            profiles["status"].value_counts().to_dict()
            if "status" in profiles.columns else {}
        ),
    })


@app.get("/anomalies")
def anomalies(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=200),
    only_anomalies: bool = True,
):
    data = read_parquet("anomaly_results.parquet")

    if only_anomalies:
        data = data[data["is_anomaly"].astype(bool)]

    data = data.sort_values(
        "anomaly_score",
        ascending=False,
    )

    total = len(data)
    start = (page - 1) * page_size
    selected = data.iloc[start:start + page_size]

    columns = [
        column for column in [
            "timestamp",
            "anomaly_score",
            "anomaly_label",
            "is_anomaly",
        ]
        if column in selected.columns
    ]

    return json_safe({
        "total": total,
        "page": page,
        "page_size": page_size,
        "records": selected[columns].to_dict(orient="records"),
    })


@app.get("/clusters")
def clusters():
    data = read_parquet("clustering_results.parquet")

    kmeans = (
        data["kmeans_cluster"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    dbscan = (
        data["dbscan_cluster"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    return json_safe({
        "total_records": len(data),
        "kmeans_distribution": kmeans,
        "dbscan_distribution": dbscan,
        "dbscan_noise_records": int(
            data["is_dbscan_noise"].astype(bool).sum()
        ),
    })


@app.get("/qbee/profiles")
def qbee_profiles():
    profiles = read_qbee_summary()

    return json_safe({
        "total": len(profiles),
        "profiles": profiles.to_dict(orient="records"),
    })


@app.get("/qbee/{behavior_id}")
def qbee_profile(behavior_id: str):
    profiles = read_qbee_summary()

    if "behavior_id" not in profiles.columns:
        raise HTTPException(
            status_code=500,
            detail="QBEE summary has no behavior_id column.",
        )

    selected = profiles[
        profiles["behavior_id"].astype(str) == behavior_id
    ]

    if selected.empty:
        raise HTTPException(
            status_code=404,
            detail=f"QBEE profile not found: {behavior_id}",
        )

    observations = read_parquet("qbee_observation_results.parquet")
    profile_observations = observations[
        observations["behavior_id"].astype(str) == behavior_id
    ]

    return json_safe({
        "profile": selected.iloc[0].to_dict(),
        "observation_count": len(profile_observations),
        "observations": profile_observations.tail(100).to_dict(
            orient="records"
        ),
    })


@app.get("/investigations/{behavior_id}")
def investigation(behavior_id: str):
    safe_id = "".join(
        character if character.isalnum() or character in "_-"
        else "_"
        for character in behavior_id
    )

    path = REPORTS_DIR / f"investigation_{safe_id}.json"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No saved investigation for {behavior_id}.",
        )

    with path.open("r", encoding="utf-8") as file:
        return json_safe(json.load(file))


class AssistantQuery(BaseModel):
    behavior_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)


@lru_cache(maxsize=1)
def get_rag_assistant():
    from src.ai_assistant.rag_assistant import RAGAssistant
    from src.ai_assistant.retriever import KnowledgeRetriever

    index_directory = MODELS_DIR / "knowledge_base"
    index_file = index_directory / "knowledge_base.faiss"

    if not index_file.exists():
        raise HTTPException(
            status_code=503,
            detail="Knowledge-base index is unavailable. Build it first.",
        )

    retriever = KnowledgeRetriever.load(index_directory)
    return RAGAssistant(retriever)


@app.post("/assistant/query")
def assistant_query(payload: AssistantQuery):
    safe_id = "".join(
        character if character.isalnum() or character in "_-"
        else "_"
        for character in payload.behavior_id
    )

    report_path = REPORTS_DIR / f"investigation_{safe_id}.json"

    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No investigation report found for {payload.behavior_id}.",
        )

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    if report.get("behavior_id") != payload.behavior_id:
        raise HTTPException(
            status_code=404,
            detail="Investigation profile identifier does not match.",
        )

    profile = report.get("profile", {})

    profile_context = {
        "behavior_id": report.get("behavior_id"),
        "status": profile.get("status"),
        "version": profile.get("version"),
        "observation_count": report.get("observation_count"),
        "anomaly_count": report.get("anomaly_count"),
        "lifetime_anomaly_rate": profile.get("lifetime_anomaly_rate"),
        "rolling_anomaly_rate": profile.get("rolling_anomaly_rate"),
        "eligible_for_review": profile.get("eligible_for_review"),
        "anomaly_examples": report.get("anomaly_examples", [])[:5],
        "dbscan_cluster_distribution": report.get(
            "dbscan_cluster_distribution", {}
        ),
        "interpretation_warning": report.get("interpretation_warning"),
        "data_boundary": report.get("data_boundary"),
    }

    contextual_question = (
        "Use the following supplied investigation profile facts as "
        "case-specific evidence. Do not invent or alter these values.\n\n"
        f"PROFILE EVIDENCE:\n{json.dumps(profile_context, default=str)}\n\n"
        f"ANALYST QUESTION:\n{payload.question}"
    )

    try:
        assistant = get_rag_assistant()
        result = assistant.investigate(
            question=contextual_question,
            top_k=payload.top_k,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Investigation assistant is unavailable: {str(exc)}",
        ) from exc

    return json_safe({
        "behavior_id": payload.behavior_id,
        "question": payload.question,
        "profile_context": profile_context,
        "evidence_count": result["evidence_count"],
        "evidence": result["evidence"],
        "answer": result["answer"],
        "generation_enabled": result["generation_enabled"],
        "mode": (
            "llm_and_retrieval"
            if result["generation_enabled"]
            else "retrieval_only"
        ),
        "interpretation_warning": report.get("interpretation_warning"),
    })
