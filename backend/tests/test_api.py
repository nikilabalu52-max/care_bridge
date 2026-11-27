from fastapi.testclient import TestClient
from app.main import app, SessionLocal, seed_demo

db = SessionLocal()
seed_demo(db)
db.close()
client = TestClient(app)


def test_login():
    response = client.post("/api/v1/auth/login", json={"email": "clinician@carebridge.health", "password": "demo1234"})
    assert response.status_code == 200
    assert "access_token" in response.json()


def test_patients():
    response = client.get("/api/v1/patients")
    assert response.status_code == 200
    assert len(response.json()) >= 1


def test_predictions():
    response = client.get("/api/v1/predictions")
    assert response.status_code == 200
    assert all("probability" in item for item in response.json())
