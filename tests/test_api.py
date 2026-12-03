from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["name"] == "Emerging Cyber"
    assert response.json()["docs"] == "/docs"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in {"healthy", "degraded"}


def test_summary_endpoint():
    response = client.get("/summary")
    assert response.status_code == 200

    data = response.json()
    assert data["total_connections"] == 1055
    assert data["anomalous_connections"] == 117
    assert data["normal_connections"] == 938
    assert data["qbee_profiles"] == 5


def test_anomalies_endpoint():
    response = client.get("/anomalies")
    assert response.status_code == 200

    data = response.json()
    assert data["total"] == 117
    assert len(data["records"]) <= 20

    if data["records"]:
        assert "anomaly_score" in data["records"][0]
        assert "is_anomaly" in data["records"][0]


def test_anomalies_pagination():
    response = client.get("/anomalies?page=1&page_size=10")
    assert response.status_code == 200
    assert response.json()["page_size"] == 10
    assert len(response.json()["records"]) <= 10


def test_clusters_endpoint():
    response = client.get("/clusters")
    assert response.status_code == 200

    data = response.json()
    assert data["total_records"] == 1055
    assert len(data["kmeans_distribution"]) == 5
    assert data["dbscan_noise_records"] == 132


def test_qbee_profiles_endpoint():
    response = client.get("/qbee/profiles")
    assert response.status_code == 200

    data = response.json()
    assert data["total"] == 5
    assert len(data["profiles"]) == 5


def test_qbee_profile_endpoint():
    response = client.get("/qbee/kmeans:0")
    assert response.status_code == 200

    data = response.json()
    assert data["profile"]["behavior_id"] == "kmeans:0"
    assert data["observation_count"] == 553


def test_unknown_qbee_profile():
    response = client.get("/qbee/unknown-profile")
    assert response.status_code == 404


def test_missing_investigation():
    response = client.get("/investigations/unknown-profile")
    assert response.status_code == 404


def test_openapi_documentation():
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert "/summary" in response.json()["paths"]
