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
    FollowUp,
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
    password_hash = bcrypt.hashpw(b"test-password", bcrypt.gensalt()).decode()
    for name, email, role in [
        ("Test Clinician", "clinician@test.local", "Clinician"),
        ("Test Coordinator", "coordinator@test.local", "Care Coordinator"),
        ("Test Analyst", "analyst@test.local", "Analyst"),
        ("Test Administrator", "admin@test.local", "Administrator"),
    ]:
        db.add(User(
            name=name,
            email=email,
            password_hash=password_hash,
            role=role,
        ))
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
    db.flush()
    db.add(FollowUp(
        intervention_id=intervention.id,
        status="Pending",
    ))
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


def auth_headers(client, email="clinician@test.local"):
    response = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "test-password"},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_login(client):
    response = client.post("/api/v1/auth/login", json={"email": "clinician@test.local", "password": "test-password"})
    assert response.status_code == 200
    assert "access_token" in response.json()


def test_patients(client):
    response = client.get("/api/v1/patients", headers=auth_headers(client))
    assert response.status_code == 200
    assert len(response.json()) >= 1


def test_predictions(client):
    response = client.get("/api/v1/predictions", headers=auth_headers(client))
    assert response.status_code == 200
    assert all("probability" in item for item in response.json())
    assert all(item["factors"] for item in response.json())
    assert all(
        factor["direction"] in ("increases", "decreases")
        and "contribution_log_odds" in factor
        for item in response.json()
        for factor in item["factors"]
    )


def test_patient_and_analytics_routes_require_authentication(client):
    assert client.get("/api/v1/patients").status_code in (401, 403)
    assert client.get("/api/v1/analytics/overview").status_code in (401, 403)


def test_analyst_is_limited_to_aggregate_analytics(client):
    headers = auth_headers(client, "analyst@test.local")

    assert client.get("/api/v1/analytics/overview", headers=headers).status_code == 200
    assert client.get("/api/v1/analytics/model-performance", headers=headers).status_code == 200
    assert client.get("/api/v1/patients", headers=headers).status_code == 403
    assert client.get("/api/v1/predictions", headers=headers).status_code == 403
    assert client.get("/api/v1/interventions", headers=headers).status_code == 403
    assert client.get("/api/v1/followups", headers=headers).status_code == 403


def test_coordinator_can_manage_followups_but_cannot_approve_care(client):
    headers = auth_headers(client, "coordinator@test.local")
    assert client.get("/api/v1/patients", headers=headers).status_code == 200
    interventions = client.get("/api/v1/interventions", headers=headers)
    followups = client.get("/api/v1/followups", headers=headers)
    assert interventions.status_code == 200
    assert followups.status_code == 200

    followup = followups.json()[0]
    update = client.patch(
        f"/api/v1/followups/{followup['id']}/status",
        headers=headers,
        json={"status": "Completed", "notes": "Follow-up completed."},
    )
    assert update.status_code == 200
    review = client.post(
        "/api/v1/reviews",
        headers=headers,
        json={
            "intervention_id": interventions.json()[0]["id"],
            "decision": "approved",
        },
    )
    assert review.status_code == 403
    assert client.get("/api/v1/analytics/overview", headers=headers).status_code == 403


def test_administrator_can_access_clinical_and_analytics_routes(client):
    headers = auth_headers(client, "admin@test.local")
    assert client.get("/api/v1/patients", headers=headers).status_code == 200
    assert client.get("/api/v1/analytics/overview", headers=headers).status_code == 200
    assert client.get("/api/v1/interventions", headers=headers).status_code == 200


def test_synthetic_capacity_estimate_exposes_assumptions_and_validates_inputs(client):
    headers = auth_headers(client, "analyst@test.local")
    demo = client.get("/api/v1/operations/capacity-demo", headers=headers)
    assert demo.status_code == 200
    assert demo.json()["is_synthetic_demo"] is True
    assert demo.json()["assumptions"]["planning_horizon_days"] == 30

    estimate = client.post(
        "/api/v1/operations/capacity-demo/estimate",
        headers=headers,
        json=demo.json()["assumptions"],
    )
    assert estimate.status_code == 200
    result = estimate.json()
    assert result["estimated_eligible_admissions"] == 75.6
    assert result["estimated_bed_days_released"] == 37.8
    assert result["estimated_bed_equivalent_capacity"] == 1.26
    assert result["staffed_bed_capacity_percent"] == 1.05
    assert "not an outcome forecast" in result["notice"]

    invalid = client.post(
        "/api/v1/operations/capacity-demo/estimate",
        headers=headers,
        json={"staffed_beds": 120, "monthly_admissions": 420,
              "eligible_admission_percent": 101, "assumed_los_reduction_days": 0.5},
    )
    assert invalid.status_code == 422


def test_synthetic_audit_examples_are_separate_and_analyst_cannot_read_case_events(client):
    clinician_headers = auth_headers(client)
    examples = client.get(
        "/api/v1/operations/capacity-demo/admissions",
        headers=clinician_headers,
    )
    assert examples.status_code == 200
    payload = examples.json()
    assert payload["is_synthetic_demo"] is True
    assert len(payload["admissions"]) == 3
    event = payload["admissions"][0]["audit_events"][0]
    assert {"actor_name", "actor_role", "action", "occurred_at", "reason"} <= set(event)

    analyst_headers = auth_headers(client, "analyst@test.local")
    assert client.get(
        "/api/v1/operations/capacity-demo/admissions",
        headers=analyst_headers,
    ).status_code == 403
    assert client.get(
        "/api/v1/operations/capacity-demo",
        headers=analyst_headers,
    ).status_code == 200


def test_admission_audit_records_who_what_when_and_why_and_is_role_protected(client):
    clinician_headers = auth_headers(client)
    intervention = client.get(
        "/api/v1/interventions",
        headers=clinician_headers,
    ).json()[0]
    review = client.post(
        "/api/v1/reviews",
        headers=clinician_headers,
        json={
            "intervention_id": intervention["id"],
            "decision": "approved",
            "comments": "Reviewed the synthetic test case and approved follow-up.",
        },
    )
    assert review.status_code == 200

    coordinator_headers = auth_headers(client, "coordinator@test.local")
    followup = client.get("/api/v1/followups", headers=coordinator_headers).json()[0]
    update = client.patch(
        f"/api/v1/followups/{followup['id']}/status",
        headers=coordinator_headers,
        json={"status": "Completed", "notes": "Contact completed for test."},
    )
    assert update.status_code == 200

    audit = client.get(
        f"/api/v1/admissions/{intervention['admission_id']}/audit",
        headers=clinician_headers,
    )
    assert audit.status_code == 200
    events = audit.json()
    assert [event["action"] for event in events] == [
        "Clinician review recorded",
        "Follow-up updated",
    ]
    assert events[0]["actor_name"] == "Test Clinician"
    assert events[0]["actor_role"] == "Clinician"
    assert events[0]["reason"] == "Reviewed the synthetic test case and approved follow-up."
    assert events[0]["occurred_at"].endswith("Z")
    assert events[1]["actor_role"] == "Care Coordinator"
    assert events[1]["reason"] == "Contact completed for test."
    assert client.get(
        f"/api/v1/admissions/{intervention['admission_id']}/audit",
        headers=auth_headers(client, "analyst@test.local"),
    ).status_code == 403


def test_admission_creation_and_rescoring_are_audited(client):
    headers = auth_headers(client)
    patient_id = client.get("/api/v1/patients", headers=headers).json()[0]["id"]
    created = client.post(
        "/api/v1/admissions",
        headers=headers,
        json={
            "patient_id": patient_id,
            "admission_date": "2026-11-20",
            "discharge_date": "2026-11-24",
            "diagnosis": "Synthetic test diagnosis",
            "reason": "Created for an authorized synthetic workflow test.",
        },
    )
    assert created.status_code == 200
    admission_id = created.json()["id"]

    scored = client.post(
        f"/api/v1/predictions/score/{admission_id}",
        headers=headers,
    )
    assert scored.status_code == 200

    events = client.get(
        f"/api/v1/admissions/{admission_id}/audit",
        headers=headers,
    ).json()
    assert [event["action"] for event in events] == [
        "Admission created",
        "Risk estimate generated",
    ]
    assert events[0]["reason"] == "Created for an authorized synthetic workflow test."
    assert events[1]["actor_role"] == "Clinician"


def test_model_performance_uses_patient_group_holdout(client):
    response = client.get(
        "/api/v1/analytics/model-performance",
        headers=auth_headers(client),
    )
    assert response.status_code == 200
    metrics = response.json()
    assert metrics["test_patients"] > 0
    assert metrics["train_patients"] > 0
    assert metrics["test_patients"] < metrics["train_patients"]
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["pr_auc"] <= 1
    assert metrics["clinical_validation"] is False


def test_department_analytics_are_based_on_recorded_encounters(client):
    response = client.get(
        "/api/v1/analytics/overview",
        headers=auth_headers(client),
    )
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
    rows = client.get("/api/v1/interventions", headers=headers).json()
    imported = [row for row in rows if row["patient_id"] == patient_id]
    assert len(imported) == 1
    assert imported[0]["status"] == "Pending review"
    assert 0 <= imported[0]["risk"] <= 100
    stats = client.get("/api/v1/analytics/overview", headers=headers).json()
    assert stats["total_discharges"] == 2
    assert stats["observed_outcome_count"] == 1

    intervention = next(row for row in rows if row["patient_id"] == patient_id)
    review_response = client.post(
        "/api/v1/reviews",
        headers=headers,
        json={"intervention_id": intervention["id"], "decision": "approved", "comments": "Reviewed."},
    )
    assert review_response.status_code == 200
    followups = client.get("/api/v1/followups", headers=headers).json()
    assert any(row["patient_id"] == patient_id for row in followups)
    audit = client.get(
        f"/api/v1/admissions/{intervention['admission_id']}/audit",
        headers=headers,
    )
    assert audit.status_code == 200
    actions = [event["action"] for event in audit.json()]
    assert {"Admission imported", "Risk estimate generated", "Recommendation created",
            "Clinician review recorded", "Follow-up created"} <= set(actions)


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
    audit = client.get(f"/api/v1/admissions/{admission_id}/audit", headers=headers)
    assert [event["action"] for event in audit.json()] == [
        "Discharge draft generated",
        "Discharge instructions approved",
    ]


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


def test_ai_discharge_draft_uses_local_generated_text_and_remains_unapproved(client, monkeypatch):
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "clinician@test.local", "password": "test-password"},
    ).json()["access_token"]
    monkeypatch.setattr(
        "app.main.generate_local_ai_text",
        lambda *args, **kwargs: "Your care team arranged a follow-up visit in Tamil.",
    )

    response = client.post(
        "/api/v1/discharge/demo/scenarios/demo-diabetes/generate-ai",
        params={"language": "ta"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    draft = response.json()
    assert draft["status"] == "Draft"
    assert draft["content"]["is_synthetic_demo"] is True
    assert draft["content"]["language"] == "ta"
    assert draft["content"]["ai_generated"] is True
    assert draft["content"]["ai_patient_summary"].startswith("Your care team")


def test_ai_explanation_uses_existing_intervention_context(client, monkeypatch):
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "clinician@test.local", "password": "test-password"},
    ).json()["access_token"]
    captured = {}

    def fake_generate(system_prompt, user_prompt, **kwargs):
        captured["system"] = system_prompt
        captured["prompt"] = user_prompt
        return "The model factors influence its estimate but do not establish causes."

    monkeypatch.setattr("app.main.generate_local_ai_text", fake_generate)
    intervention = client.get("/api/v1/interventions", headers={
        "Authorization": f"Bearer {token}",
    }).json()[0]

    response = client.post(
        f"/api/v1/interventions/{intervention['id']}/explain-ai",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert "do not establish causes" in response.json()["explanation"]
    assert intervention["intervention_type"] in captured["prompt"]
    assert intervention["status"] in captured["prompt"]
    assert "Test care plan" not in captured["prompt"]
    assert "Test Patient" not in captured["prompt"]
    assert "model_factors" in captured["prompt"]
    assert "do not suggest" in captured["system"].lower()
    assert "current status verbatim" in captured["system"]


def test_ai_status_reports_local_model_unavailable(client, monkeypatch):
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "clinician@test.local", "password": "test-password"},
    ).json()["access_token"]
    monkeypatch.setattr(
        "app.main.get_local_ai_status",
        lambda: {
            "ready": False,
            "model": "qwen2.5:3b",
            "message": "Local Ollama is not running.",
        },
    )

    response = client.get(
        "/api/v1/ai/status",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["ready"] is False
    assert "Ollama is not running" in response.json()["message"]


def test_ai_draft_returns_explicit_error_when_model_is_unavailable(client, monkeypatch):
    token = client.post(
        "/api/v1/auth/login",
        json={"email": "clinician@test.local", "password": "test-password"},
    ).json()["access_token"]
    monkeypatch.setattr(
        "app.ai_service.get_local_ai_status",
        lambda: {
            "ready": False,
            "model": "qwen2.5:3b",
            "message": "Model qwen2.5:3b is not installed.",
        },
    )

    response = client.post(
        "/api/v1/discharge/demo/scenarios/demo-diabetes/generate-ai",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 503
    assert "not installed" in response.json()["detail"]
