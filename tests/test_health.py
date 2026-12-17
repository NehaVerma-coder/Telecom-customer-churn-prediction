from fastapi.testclient import TestClient

from api.app import app


def test_health_reports_loaded_model() -> None:
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "1.0.0",
    }
