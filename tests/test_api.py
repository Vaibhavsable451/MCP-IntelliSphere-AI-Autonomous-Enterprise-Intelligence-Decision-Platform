from fastapi.testclient import TestClient

from app.api import app


client = TestClient(app)


def test_profile_endpoint_returns_quality_checks():
    response = client.post(
        "/profile",
        files={"file": ("sample.csv", b"feature,label\n1,a\n2,b\n", "text/csv")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["profile"]["rows"] == 2
    assert result["quality"]["score"] == 100
    assert result["columns"][0]["column"] == "feature"


def test_anomaly_endpoint_returns_flagged_rows():
    response = client.post(
        "/anomalies",
        data={"contamination": 0.2},
        files={"file": ("sample.csv", b"feature\n1\n1\n1\n1\n100\n", "text/csv")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["scanned"] == 5
    assert result["flagged"] > 0
    assert len(result["records"]) == result["flagged"]


def test_anomaly_endpoint_rejects_invalid_contamination():
    response = client.post(
        "/anomalies",
        data={"contamination": 0.5},
        files={"file": ("sample.csv", b"feature\n1\n2\n", "text/csv")},
    )

    assert response.status_code == 422
