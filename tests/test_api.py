import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app import app

def test_empty_input_is_rejected():
    client = app.test_client()
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 400

def test_health_endpoint_exists():
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code in (200, 503)
