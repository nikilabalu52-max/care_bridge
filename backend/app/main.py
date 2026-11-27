import os
from datetime import date, datetime, timedelta
from typing import Optional

import bcrypt
import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pydantic import BaseModel
from sqlalchemy import Column, Date, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, text
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./hospital.db")
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

SECRET_KEY = os.getenv("JWT_SECRET", "development-only-change-this-secret")
ALGORITHM = "HS256"
security = HTTPBearer()


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    email = Column(String, unique=True, nullable=False)
    password_hash = Column(String, nullable=False)
    role = Column(String, nullable=False)


class Patient(Base):
    __tablename__ = "patients"
    id = Column(Integer, primary_key=True)
    external_id = Column(String, unique=True, nullable=False)
    name = Column(String, nullable=False)
    age = Column(Integer, nullable=False)
    gender = Column(String, nullable=False)
    department = Column(String, nullable=False)
    diagnoses = Column(String, default="")
    previous_admissions = Column(Integer, default=0)
    previous_readmissions = Column(Integer, default=0)
    medication_count = Column(Integer, default=0)
    medication_changes = Column(Integer, default=0)
    length_of_stay = Column(Integer, default=1)
    follow_up_required = Column(String, default="No")
    admissions = relationship("Admission", back_populates="patient")


class Admission(Base):
    __tablename__ = "admissions"
    id = Column(Integer, primary_key=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    admission_date = Column(Date, nullable=True)
    discharge_date = Column(Date, nullable=True)
    diagnosis = Column(String, nullable=False)
    discharge_disposition = Column(String, default="Home")
    observed_readmission = Column(Integer, default=0)
    patient = relationship("Patient", back_populates="admissions")


class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True)
    admission_id = Column(Integer, ForeignKey("admissions.id"), nullable=False)
    probability = Column(Float, nullable=False)
    risk_category = Column(String, nullable=False)
    model_version = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class Intervention(Base):
    __tablename__ = "interventions"
    id = Column(Integer, primary_key=True)
    admission_id = Column(Integer, ForeignKey("admissions.id"), nullable=False)
    intervention_type = Column(String, nullable=False)
    reason = Column(Text, nullable=False)
    priority = Column(String, nullable=False)
    status = Column(String, default="Pending review")
    due_date = Column(Date)
    coordinator_id = Column(Integer, nullable=True)


class Review(Base):
    __tablename__ = "clinician_reviews"
    id = Column(Integer, primary_key=True)
    intervention_id = Column(Integer, ForeignKey("interventions.id"), nullable=False)
    reviewer_id = Column(Integer, nullable=True)
    decision = Column(String, nullable=False)
    comments = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)


class FollowUp(Base):
    __tablename__ = "followups"
    id = Column(Integer, primary_key=True)
    intervention_id = Column(Integer, ForeignKey("interventions.id"), nullable=False)
    status = Column(String, default="Pending")
    assigned_to = Column(Integer, nullable=True)
    notes = Column(Text, default="")
    scheduled_date = Column(Date, nullable=True)
    completed_date = Column(Date, nullable=True)


Base.metadata.create_all(engine)


class LoginInput(BaseModel):
    email: str
    password: str


class PatientInput(BaseModel):
    external_id: str
    name: str
    age: int
    gender: str
    department: str
    diagnoses: str = ""
    previous_admissions: int = 0
    previous_readmissions: int = 0
    medication_count: int = 0
    medication_changes: int = 0
    length_of_stay: int = 1
    follow_up_required: str = "No"


class AdmissionInput(BaseModel):
    patient_id: int
    admission_date: date
    discharge_date: date
    diagnosis: str
    discharge_disposition: str = "Home"


class ReviewInput(BaseModel):
    decision: str
    comments: str = ""


class FollowUpInput(BaseModel):
    status: str
    notes: str = ""
    scheduled_date: Optional[date] = None


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_token(user_id: int, role: str):
    payload = {"sub": str(user_id), "role": role, "exp": datetime.utcnow() + timedelta(hours=8)}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security), db=Depends(get_db)):
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        user = db.get(User, int(payload["sub"]))
        if not user:
            raise HTTPException(status_code=401, detail="Invalid credentials")
        return user
    except (JWTError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid or expired token")


FEATURE_COLUMNS = [
    "age", "gender", "previous_admissions", "previous_readmissions",
    "medication_count", "medication_changes", "length_of_stay",
    "diagnosis", "department",
]
MODEL_PATH = os.getenv("MODEL_PATH", "./models/readmission_model.joblib")


def train_model():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=296)
        data = dataset.data.features.copy()
        target = dataset.data.targets["readmitted"]
    except Exception as exc:
        raise RuntimeError(
            "The UCI Diabetes 130-US Hospitals dataset is unavailable. "
            "Install dependencies and provide network access, then restart the application."
        ) from exc

    data["outcome"] = (target == "<30").astype(int)
    data = data.drop(columns=["encounter_id", "patient_nbr"], errors="ignore")
    data["age"] = data["age"].fillna("[0-10)").astype(str)
    data["gender"] = data["gender"].replace("Unknown/Invalid", np.nan)
    data["diagnosis"] = data["diag_1"].fillna("Unknown").astype(str)
    data["department"] = data["medical_specialty"].fillna("Unknown").astype(str)
    data["previous_admissions"] = data["number_inpatient"].fillna(0)
    data["previous_readmissions"] = data["number_inpatient"].fillna(0)
    data["medication_count"] = data["num_medications"].fillna(0)
    data["medication_changes"] = data["change"].fillna("No").map(lambda value: 1 if str(value).strip().lower() == "ch" else 0)
    data["length_of_stay"] = data["time_in_hospital"].fillna(1)
    data["age"] = data["age"].replace({
        "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
        "[40-50)": 45, "[50-60)": 55, "[60-70)": 65,
        "[70-80)": 75, "[80-90)": 85, "[90-100)": 95,
    }).apply(pd.to_numeric, errors="coerce").fillna(55)
    numeric = [c for c in FEATURE_COLUMNS if c not in ("gender", "diagnosis", "department")]
    categorical = ["gender", "diagnosis", "department"]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    model = Pipeline([("preprocess", preprocessor), ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))])
    model.fit(data[FEATURE_COLUMNS], data["outcome"])
    joblib.dump(model, MODEL_PATH)
    return model


if not os.path.exists(MODEL_PATH):
    ml_model = train_model()
else:
    ml_model = joblib.load(MODEL_PATH)


def seed_demo(db):
    if db.query(User).count() == 0:
        password = bcrypt.hashpw(b"demo1234", bcrypt.gensalt()).decode()
        for name, email, role in [
            ("Dr. Maya Chen", "clinician@carebridge.health", "Clinician"),
            ("Alex Morgan", "coordinator@carebridge.health", "Care Coordinator"),
            ("Jordan Lee", "admin@carebridge.health", "Administrator"),
        ]:
            db.add(User(name=name, email=email, password_hash=password, role=role))
    db.commit()

    if db.query(Patient).count() == 0:
        try:
            from ucimlrepo import fetch_ucirepo
            dataset = fetch_ucirepo(id=296)
            records = dataset.data.original.copy()
        except Exception as exc:
            raise RuntimeError("Unable to load the UCI Diabetes 130-US Hospitals dataset.") from exc

        records = records.drop_duplicates(subset=["patient_nbr"]).head(500)

        age_map = {
            "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
            "[40-50)": 45, "[50-60)": 55, "[60-70)": 65,
            "[70-80)": 75, "[80-90)": 85, "[90-100)": 95,
        }
        for _, row in records.iterrows():
            patient_id = str(row["patient_nbr"])
            gender = str(row.get("gender", "Unknown"))
            department = str(row.get("medical_specialty", "Unknown"))
            diagnosis = str(row.get("diag_1", "Unknown"))
            if gender.lower() in ("nan", "unknown/invalid", "none"):
                gender = "Unknown"
            if department.lower() in ("nan", "none"):
                department = "Not specified"
            if diagnosis.lower() in ("nan", "none"):
                diagnosis = "Unknown"
            patient = Patient(
                external_id=f"UCI-{patient_id}",
                name=f"UCI Patient {patient_id}",
                age=age_map.get(str(row.get("age", "[50-60)")), 55),
                gender=gender,
                department=department,
                diagnoses=diagnosis,
                previous_admissions=int(row.get("number_inpatient", 0) or 0),
                previous_readmissions=int(row.get("number_inpatient", 0) or 0),
                medication_count=int(row.get("num_medications", 0) or 0),
                medication_changes=1 if str(row.get("change", "No")).strip().lower() == "ch" else 0,
                length_of_stay=int(row.get("time_in_hospital", 1) or 1),
                follow_up_required="Dataset encounter",
            )
            db.add(patient)
            db.flush()
            admission = Admission(
                patient_id=patient.id,
                admission_date=None,
                discharge_date=None,
                diagnosis=str(row.get("diag_1", "Unknown")),
                discharge_disposition=str(row.get("discharge_disposition_id", "Unknown")),
                observed_readmission=1 if row["readmitted"] == "<30" else 0,
            )
            db.add(admission)
        db.commit()

    if db.query(Prediction).count() == 0:
        for admission in db.query(Admission).all():
            patient = db.get(Patient, admission.patient_id)
            features = pd.DataFrame([{
                "age": patient.age, "gender": patient.gender,
                "previous_admissions": patient.previous_admissions,
                "previous_readmissions": patient.previous_readmissions,
                "medication_count": patient.medication_count,
                "medication_changes": patient.medication_changes,
                "length_of_stay": patient.length_of_stay,
                "diagnosis": admission.diagnosis, "department": patient.department,
            }])
            probability = float(ml_model.predict_proba(features)[0][1])
            category = "Critical" if probability >= .8 else "High" if probability >= .6 else "Medium" if probability >= .3 else "Low"
            db.add(Prediction(admission_id=admission.id, probability=probability,
                              risk_category=category, model_version="logistic-v1"))
        db.commit()

    if db.query(Intervention).count() == 0:
        for admission in db.query(Admission).all():
            patient = db.get(Patient, admission.patient_id)
            prediction = db.query(Prediction).filter(Prediction.admission_id == admission.id).first()
            if patient.previous_admissions >= 3:
                kind, reason = "Clinical review + early follow-up", "Multiple previous admissions may increase readmission risk."
            elif patient.medication_changes >= 2:
                kind, reason = "Medication reconciliation", "Recent medication changes require a clinician-led review."
            else:
                kind, reason = "Routine follow-up", "Continue the standard post-discharge follow-up plan."
            db.add(Intervention(admission_id=admission.id, intervention_type=kind, reason=reason,
                                priority="High" if prediction.risk_category in ("High", "Critical") else "Normal",
                                status="Pending review", due_date=date.today() + timedelta(days=7)))
        db.commit()


app = FastAPI(title="CareBridge Readmission Risk API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def startup():
    db = SessionLocal()
    seed_demo(db)
    db.close()


@app.post("/api/v1/auth/login")
def login(payload: LoginInput, db=Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email.lower()).first()
    if not user or not bcrypt.checkpw(payload.password.encode(), user.password_hash.encode()):
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    return {"access_token": create_token(user.id, user.role), "token_type": "bearer",
            "user": {"id": user.id, "name": user.name, "email": user.email, "role": user.role}}


@app.get("/api/v1/auth/me")
def me(user=Depends(get_current_user)):
    return {"id": user.id, "name": user.name, "email": user.email, "role": user.role}


@app.get("/api/v1/patients")
def patients(search: str = "", department: str = "", db=Depends(get_db)):
    query = db.query(Patient)
    if search:
        query = query.filter(Patient.external_id.ilike(f"%{search}%") | Patient.name.ilike(f"%{search}%"))
    if department:
        query = query.filter(Patient.department == department)
    return [{"id": p.id, "external_id": p.external_id, "name": p.name, "age": p.age,
             "gender": p.gender, "department": p.department, "diagnoses": p.diagnoses,
             "previous_admissions": p.previous_admissions, "length_of_stay": p.length_of_stay,
             "medication_count": p.medication_count} for p in query.all()]


@app.post("/api/v1/patients")
def create_patient(payload: PatientInput, db=Depends(get_db), user=Depends(get_current_user)):
    if db.query(Patient).filter(Patient.external_id == payload.external_id).first():
        raise HTTPException(status_code=409, detail="Patient ID already exists")
    patient = Patient(**payload.model_dump())
    db.add(patient)
    db.commit()
    db.refresh(patient)
    return {"id": patient.id, "external_id": patient.external_id, "name": patient.name}


@app.get("/api/v1/patients/{patient_id}")
def patient_detail(patient_id: int, db=Depends(get_db)):
    patient = db.get(Patient, patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    admissions = db.query(Admission).filter(Admission.patient_id == patient_id).all()
    return {"id": patient.id, "external_id": patient.external_id, "name": patient.name, "age": patient.age,
            "gender": patient.gender, "department": patient.department, "diagnoses": patient.diagnoses,
            "previous_admissions": patient.previous_admissions, "previous_readmissions": patient.previous_readmissions,
            "medication_count": patient.medication_count, "medication_changes": patient.medication_changes,
            "length_of_stay": patient.length_of_stay, "follow_up_required": patient.follow_up_required,
            "admissions": [{"id": a.id, "admission_date": str(a.admission_date),
                            "discharge_date": str(a.discharge_date), "diagnosis": a.diagnosis} for a in admissions]}


@app.post("/api/v1/patients/upload")
async def upload_csv(file: UploadFile = File(...), db=Depends(get_db), user=Depends(get_current_user)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted")
    content = await file.read()
    try:
        data = pd.read_csv(pd.io.common.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {exc}")
    required = {"patient_id", "name", "age", "gender", "department", "diagnosis"}
    missing = required - set(data.columns)
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing columns: {', '.join(sorted(missing))}")
    added = 0
    for _, row in data.iterrows():
        if db.query(Patient).filter(Patient.external_id == str(row["patient_id"])).first():
            continue
        db.add(Patient(external_id=str(row["patient_id"]), name=str(row["name"]),
                       age=int(row["age"]), gender=str(row["gender"]), department=str(row["department"]),
                       diagnoses=str(row["diagnosis"]),
                       previous_admissions=int(row.get("previous_admissions", 0) or 0),
                       length_of_stay=int(row.get("length_of_stay", 1) or 1),
                       medication_count=int(row.get("medication_count", 0) or 0)))
        added += 1
    db.commit()
    return {"added": added, "rows": len(data)}


@app.post("/api/v1/admissions")
def create_admission(payload: AdmissionInput, db=Depends(get_db), user=Depends(get_current_user)):
    if not db.get(Patient, payload.patient_id):
        raise HTTPException(status_code=404, detail="Patient not found")
    admission = Admission(**payload.model_dump())
    db.add(admission)
    db.commit()
    db.refresh(admission)
    return {"id": admission.id}


@app.post("/api/v1/predictions/score/{admission_id}")
def score_admission(admission_id: int, db=Depends(get_db)):
    admission = db.get(Admission, admission_id)
    if not admission:
        raise HTTPException(status_code=404, detail="Admission not found")
    patient = db.get(Patient, admission.patient_id)
    features = pd.DataFrame([{
        "age": patient.age, "gender": patient.gender,
        "previous_admissions": patient.previous_admissions,
        "previous_readmissions": patient.previous_readmissions,
        "medication_count": patient.medication_count,
        "medication_changes": patient.medication_changes,
        "length_of_stay": patient.length_of_stay,
        "diagnosis": admission.diagnosis, "department": patient.department,
    }])
    probability = float(ml_model.predict_proba(features)[0][1])
    category = "Critical" if probability >= .8 else "High" if probability >= .6 else "Medium" if probability >= .3 else "Low"
    prediction = Prediction(admission_id=admission_id, probability=probability,
                            risk_category=category, model_version="logistic-v1")
    db.add(prediction)
    db.commit()
    db.refresh(prediction)
    return prediction_payload(prediction, patient, admission)


def prediction_payload(prediction, patient, admission):
    numeric = [
        ("Previous hospital admissions", patient.previous_admissions, "High" if patient.previous_admissions >= 3 else "Moderate"),
        ("Length of stay", patient.length_of_stay, "High" if patient.length_of_stay >= 7 else "Moderate"),
        ("Medication changes", patient.medication_changes, "High" if patient.medication_changes >= 3 else "Moderate"),
        ("Previous readmissions", patient.previous_readmissions, "High" if patient.previous_readmissions >= 2 else "Moderate"),
    ]
    top = sorted(numeric, key=lambda x: x[1], reverse=True)[:4]
    return {
        "id": prediction.id,
        "patient_id": patient.external_id,
        "patient_name": patient.name,
        "admission_id": admission.id,
        "department": patient.department,
        "probability": round(prediction.probability * 100),
        "risk_category": prediction.risk_category,
        "model_version": prediction.model_version,
        "created_at": str(prediction.created_at),
        "factors": [{"name": name, "impact": impact, "value": value,
                     "direction": "Increases risk" if value >= 2 else "Minor contribution"} for name, value, impact in top],
    }


@app.get("/api/v1/predictions")
def predictions(db=Depends(get_db)):
    rows = []
    for prediction in db.query(Prediction).order_by(Prediction.probability.desc()).all():
        admission = db.get(Admission, prediction.admission_id)
        patient = db.get(Patient, admission.patient_id)
        rows.append(prediction_payload(prediction, patient, admission))
    return rows


@app.get("/api/v1/predictions/{prediction_id}")
def prediction_detail(prediction_id: int, db=Depends(get_db)):
    prediction = db.get(Prediction, prediction_id)
    if not prediction:
        raise HTTPException(status_code=404, detail="Prediction not found")
    admission = db.get(Admission, prediction.admission_id)
    patient = db.get(Patient, admission.patient_id)
    return prediction_payload(prediction, patient, admission)


@app.get("/api/v1/interventions")
def interventions(db=Depends(get_db)):
    rows = []
    for intervention in db.query(Intervention).all():
        admission = db.get(Admission, intervention.admission_id)
        patient = db.get(Patient, admission.patient_id)
        prediction = db.query(Prediction).filter(Prediction.admission_id == admission.id).order_by(Prediction.id.desc()).first()
        followup = db.query(FollowUp).filter(FollowUp.intervention_id == intervention.id).first()
        rows.append({
            "id": intervention.id, "patient_id": patient.external_id, "patient_name": patient.name,
            "department": patient.department, "risk": round(prediction.probability * 100) if prediction else 0,
            "risk_category": prediction.risk_category if prediction else "Low",
            "intervention_type": intervention.intervention_type, "reason": intervention.reason,
            "priority": intervention.priority, "status": intervention.status,
            "due_date": str(intervention.due_date) if intervention.due_date else None,
            "followup_status": followup.status if followup else "Pending",
        })
    return sorted(rows, key=lambda r: r["risk"], reverse=True)


@app.post("/api/v1/reviews")
def create_review(payload: dict, db=Depends(get_db), user=Depends(get_current_user)):
    if user.role not in ("Clinician", "Administrator"):
        raise HTTPException(status_code=403, detail="Clinician review permission required")
    intervention = db.get(Intervention, int(payload["intervention_id"]))
    if not intervention:
        raise HTTPException(status_code=404, detail="Intervention not found")
    decision = payload["decision"]
    if decision not in ("approved", "modified", "rejected", "escalated"):
        raise HTTPException(status_code=400, detail="Invalid decision")
    review = Review(intervention_id=intervention.id, reviewer_id=user.id,
                    decision=decision, comments=payload.get("comments", ""),
                    created_at=datetime.utcnow())
    intervention.status = "Approved" if decision in ("approved", "modified") else "Rejected" if decision == "rejected" else "Escalated"
    db.add(review)
    db.commit()
    if decision in ("approved", "modified"):
        if not db.query(FollowUp).filter(FollowUp.intervention_id == intervention.id).first():
            db.add(FollowUp(intervention_id=intervention.id, status="Pending",
                            scheduled_date=date.today() + timedelta(days=7)))
            db.commit()
    return {"id": review.id, "decision": decision, "status": intervention.status}


@app.get("/api/v1/followups")
def followups(db=Depends(get_db)):
    rows = []
    for followup in db.query(FollowUp).all():
        intervention = db.get(Intervention, followup.intervention_id)
        admission = db.get(Admission, intervention.admission_id)
        patient = db.get(Patient, admission.patient_id)
        rows.append({
            "id": followup.id, "patient_id": patient.external_id, "patient_name": patient.name,
            "activity": intervention.intervention_type, "status": followup.status,
            "scheduled_date": str(followup.scheduled_date) if followup.scheduled_date else None,
            "notes": followup.notes,
        })
    return rows


@app.patch("/api/v1/followups/{followup_id}/status")
def update_followup(followup_id: int, payload: FollowUpInput, db=Depends(get_db), user=Depends(get_current_user)):
    followup = db.get(FollowUp, followup_id)
    if not followup:
        raise HTTPException(status_code=404, detail="Follow-up not found")
    followup.status = payload.status
    followup.notes = payload.notes
    if payload.scheduled_date:
        followup.scheduled_date = payload.scheduled_date
    if payload.status == "Completed":
        followup.completed_date = date.today()
    db.commit()
    return {"id": followup.id, "status": followup.status}


@app.get("/api/v1/analytics/overview")
def analytics(db=Depends(get_db)):
    patients = db.query(Patient).count()
    predictions = db.query(Prediction).all()
    high_risk = sum(1 for p in predictions if p.risk_category in ("High", "Critical"))
    interventions = db.query(Intervention).all()
    approved = sum(1 for i in interventions if i.status in ("Approved", "Completed"))
    followups = db.query(FollowUp).all()
    completed = sum(1 for f in followups if f.status == "Completed")
    observed = sum(1 for a in db.query(Admission).all() if a.observed_readmission)
    return {
        "total_discharges": db.query(Admission).count(),
        "high_risk": high_risk,
        "pending_reviews": sum(1 for i in interventions if i.status == "Pending review"),
        "approved_interventions": approved,
        "completed_followups": completed,
        "completion_rate": round(completed / len(followups) * 100) if followups else 0,
        "observed_readmission_rate": round(observed / db.query(Admission).count() * 100) if db.query(Admission).count() else 0,
        "risk_distribution": [
            {"name": category, "value": sum(1 for p in predictions if p.risk_category == category)}
            for category in ("Critical", "High", "Medium", "Low")
        ],
        "department_trends": [
            {"department": department, "patients": sum(1 for p in db.query(Patient).all() if p.department == department)}
            for department in sorted(set(p.department for p in db.query(Patient).all()))
        ],
    }
