import uuid

import bcrypt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.main import (
    Admission,
    app,
    Base,
    Intervention,
    Patient,
    Prediction,
    User,
    get_db,
    ml_model,
    model_input_for_patient,
    risk_category,
    MODEL_VERSION,
)


@pytest.fixture
def client(tmp_path):
    database_path = tmp_path / "test.db"
    test_engine = create_engine(
        f"sqlite:///{database_path}",
        connect_args={"check_same_thread": False},
    )
    TestSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(test_engine)
    db = TestSession()
    user = User(
        name="Test Clinician",
        email="clinician@test.local",
        password_hash=bcrypt.hashpw(b"test-password", bcrypt.gensalt()).decode(),
        role="Clinician",
    )
    db.add(user)
    db.flush()
    patient = Patient(
        external_id=f"TEST-{uuid.uuid4().hex[:8]}",
        name="Test Patient",
        age=64,
        gender="Female",
        department="Cardiology",
        diagnoses="Heart failure",
        previous_admissions=2,
        previous_readmissions=1,
        medication_count=6,
        medication_changes=1,
        length_of_stay=5,
    )
    db.add(patient)
    db.flush()
    admission = Admission(
        patient_id=patient.id,
        diagnosis=patient.diagnoses,
        observed_readmission=1,
    )
    db.add(admission)
    db.flush()
    probability = float(ml_model.predict_proba(
        model_input_for_patient(patient, admission.diagnosis)
    )[0][1])
    db.add(Prediction(
        admission_id=admission.id,
        probability=probability,
        risk_category=risk_category(probability),
        model_version=MODEL_VERSION,
    ))
    intervention = Intervention(
        admission_id=admission.id,
        intervention_type="Early follow-up assessment",
        reason="Test care plan",
        priority="Normal",
        status="Pending review",
    )
    db.add(intervention)
    db.commit()
    db.close()

    def override_get_db():
        session = TestSession()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    yield TestClient(app)
    app.dependency_overrides.clear()
    test_engine.dispose()


def test_login(client):
    response = client.post("/api/v1/auth/login", json={"email": "clinician@test.local", "password": "test-password"})
    assert response.status_code == 200
    assert "access_token" in response.json()


def test_patients(client):
    response = client.get("/api/v1/patients")
    assert response.status_code == 200
    assert len(response.json()) >= 1


def test_predictions(client):
    response = client.get("/api/v1/predictions")
    assert response.status_code == 200
    assert all("probability" in item for item in response.json())
    assert all(item["factors"] for item in response.json())
    assert all(
        factor["direction"] in ("increases", "decreases")
        and "contribution_log_odds" in factor
        for item in response.json()
        for factor in item["factors"]
    )


def test_model_performance_uses_patient_group_holdout(client):
    response = client.get("/api/v1/analytics/model-performance")
    assert response.status_code == 200
    metrics = response.json()
    assert metrics["test_patients"] > 0
    assert metrics["train_patients"] > 0
    assert metrics["test_patients"] < metrics["train_patients"]
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["pr_auc"] <= 1
    assert metrics["clinical_validation"] is False


def test_department_analytics_are_based_on_recorded_encounters(client):
    response = client.get("/api/v1/analytics/overview")
    assert response.status_code == 200
    departments = response.json()["department_trends"]
    assert departments
    assert all("observed_rate" in item and "predicted_rate" in item for item in departments)


def test_csv_upload_creates_scored_encounter_and_pending_intervention(client):
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "clinician@test.local", "password": "test-password"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    patient_id = f"UPLOAD-{uuid.uuid4().hex[:10]}"
    csv_content = (
        "patient_id,name,age,gender,department,diagnosis,previous_admissions,"
        "previous_readmissions,medication_count,medication_changes,length_of_stay\n"
        f"{patient_id},Demo Import,61,Female,Cardiology,Heart failure,2,1,6,1,4\n"
    )
    response = client.post(
        "/api/v1/patients/upload",
        headers=headers,
        files={"file": ("patients.csv", csv_content, "text/csv")},
    )
    assert response.status_code == 200
    assert response.json()["added"] == 1
    rows = client.get("/api/v1/interventions").json()
    imported = [row for row in rows if row["patient_id"] == patient_id]
    assert len(imported) == 1
    assert imported[0]["status"] == "Pending review"
    assert 0 <= imported[0]["risk"] <= 100
    stats = client.get("/api/v1/analytics/overview").json()
    assert stats["total_discharges"] == 2
    assert stats["observed_outcome_count"] == 1

    intervention = next(row for row in rows if row["patient_id"] == patient_id)
    review_response = client.post(
        "/api/v1/reviews",
        headers=headers,
        json={"intervention_id": intervention["id"], "decision": "approved", "comments": "Reviewed."},
    )
    assert review_response.status_code == 200
    followups = client.get("/api/v1/followups").json()
    assert any(row["patient_id"] == patient_id for row in followups)


def test_discharge_summary_requires_approval_and_records_clinician(client):
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "clinician@test.local", "password": "test-password"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    admissions = client.get("/api/v1/discharge/admissions", headers=headers)
    assert admissions.status_code == 200
    admission_id = admissions.json()[0]["admission_id"]
    generated = client.post(
        f"/api/v1/discharge/{admission_id}/generate",
        headers=headers,
    )
    assert generated.status_code == 200
    draft = generated.json()
    assert draft["status"] == "Draft"
    assert "must review" in draft["content"]["review_notice"]
    approved = client.post(
        f"/api/v1/discharge/summaries/{draft['id']}/approve",
        headers=headers,
        json={"content": draft["content"]},
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "Approved"


@pytest.mark.parametrize(
    ("language", "expected_label"),
    [
        ("ta", "நோயாளி"),
        ("ml", "രോഗി"),
        ("hi", "मरीज़"),
        ("te", "రోగి"),
        ("kn", "ರೋಗಿ"),
    ],
)
def test_discharge_drafts_are_localized_without_making_up_missing_data(client, language, expected_label):
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "clinician@test.local", "password": "test-password"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    admissions = client.get("/api/v1/discharge/admissions", headers=headers).json()
    admission_id = admissions[0]["admission_id"]
    response = client.post(
        f"/api/v1/discharge/{admission_id}/generate",
        params={"language": language},
        headers=headers,
    )
    assert response.status_code == 200
    content = response.json()["content"]
    assert content["language"] == language
    assert content["labels"]["patient"] == expected_label
    assert content["discharge_date"] != "Not recorded"
    assert content["review_notice"]
    assert content["follow_up_arrangements"]


def test_discharge_draft_rejects_unsupported_language(client):
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "clinician@test.local", "password": "test-password"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    admission_id = client.get(
        "/api/v1/discharge/admissions", headers=headers
    ).json()[0]["admission_id"]
    response = client.post(
        f"/api/v1/discharge/{admission_id}/generate",
        params={"language": "fr"},
        headers=headers,
    )
    assert response.status_code == 422


def test_synthetic_discharge_scenarios_are_separate_and_require_clinician_approval(client):
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "clinician@test.local", "password": "test-password"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    real_admissions_before = client.get(
        "/api/v1/discharge/admissions", headers=headers
    ).json()

    scenarios = client.get(
        "/api/v1/discharge/demo/scenarios", headers=headers
    ).json()
    assert len(scenarios) == 3
    assert all(item["is_synthetic_demo"] for item in scenarios)
    assert all(item["patient_id"].startswith("DEMO-DIS-") for item in scenarios)

    scenario_id = "demo-diabetes"
    generated = client.post(
        f"/api/v1/discharge/demo/scenarios/{scenario_id}/generate",
        params={"language": "ta"},
        headers=headers,
    )
    assert generated.status_code == 200
    draft = generated.json()
    assert draft["status"] == "Draft"
    assert draft["content"]["is_synthetic_demo"] is True
    assert draft["content"]["language"] == "ta"
    assert draft["content"]["admission_reason"] == "வகை 2 நீரிழிவு"
    assert "Metformin" in draft["content"]["medication_information"]
    assert "கற்பனையானது" in draft["content"]["synthetic_notice"]
    assert draft["content"]["follow_up_arrangements"]

    approved = client.post(
        f"/api/v1/discharge/demo/summaries/{draft['id']}/approve",
        headers=headers,
        json={"content": draft["content"]},
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "Approved"

    real_admissions_after = client.get(
        "/api/v1/discharge/admissions", headers=headers
    ).json()
    assert real_admissions_after == real_admissions_before


@pytest.mark.parametrize("language", ["en", "ta", "ml", "hi", "te", "kn"])
def test_synthetic_discharge_drafts_support_every_language(client, language):
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "clinician@test.local", "password": "test-password"},
    ).json()["access_token"]
    response = client.post(
        "/api/v1/discharge/demo/scenarios/demo-diabetes/generate",
        params={"language": language},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    content = response.json()["content"]
    assert content["language"] == language
    assert content["is_synthetic_demo"] is True
    assert content["synthetic_notice"]
    assert content["medication_information"]
    assert content["follow_up_arrangements"]
