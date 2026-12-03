import os
import json
from functools import lru_cache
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
from pydantic import BaseModel, Field
from sqlalchemy import Column, Date, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GroupShuffleSplit

from app.discharge_demo_data import (
    SYNTHETIC_DISCHARGE_SCENARIOS,
    synthetic_discharge_scenarios,
)
from app.ai_service import (
    OLLAMA_MODEL,
    generate_local_ai_text,
    get_local_ai_status,
)
from app.translations import DISCHARGE_COPY, LANGUAGES, SYNTHETIC_DISCHARGE_COPY
from app.operations_demo_data import CAPACITY_DEFAULTS, synthetic_capacity_admissions

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./hospital.db")
OUTCOME_UNKNOWN = 2
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

SECRET_KEY = os.getenv("JWT_SECRET", "development-only-change-this-secret")
ALGORITHM = "HS256"
security = HTTPBearer()

ROLE_CLINICIAN = "Clinician"
ROLE_COORDINATOR = "Care Coordinator"
ROLE_ANALYST = "Analyst"
ROLE_ADMINISTRATOR = "Administrator"
VALID_ROLES = {
    ROLE_CLINICIAN,
    ROLE_COORDINATOR,
    ROLE_ANALYST,
    ROLE_ADMINISTRATOR,
}
CLINICAL_READ_ROLES = (
    ROLE_CLINICIAN,
    ROLE_COORDINATOR,
    ROLE_ADMINISTRATOR,
)
CLINICAL_WRITE_ROLES = (ROLE_CLINICIAN, ROLE_ADMINISTRATOR)
ANALYTICS_ROLES = (
    ROLE_CLINICIAN,
    ROLE_ANALYST,
    ROLE_ADMINISTRATOR,
)
OPERATIONS_ROLES = (*CLINICAL_READ_ROLES, ROLE_ANALYST)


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
    observed_readmission = Column(Integer, nullable=False, default=OUTCOME_UNKNOWN)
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


class DischargeSummary(Base):
    __tablename__ = "discharge_summaries"
    id = Column(Integer, primary_key=True)
    admission_id = Column(Integer, ForeignKey("admissions.id"), nullable=False)
    content = Column(Text, nullable=False)
    status = Column(String, default="Draft")
    approved_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class AdmissionAuditEvent(Base):
    __tablename__ = "admission_audit_events"
    id = Column(Integer, primary_key=True)
    admission_id = Column(Integer, ForeignKey("admissions.id"), nullable=False, index=True)
    actor_user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    actor_name = Column(String, nullable=False)
    actor_role = Column(String, nullable=False)
    action = Column(String, nullable=False)
    reason = Column(Text, nullable=False)
    details = Column(Text, nullable=False, default="{}")
    occurred_at = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)


class SyntheticDischargeSummary(Base):
    __tablename__ = "synthetic_discharge_summaries"
    id = Column(Integer, primary_key=True)
    scenario_id = Column(String, nullable=False, index=True)
    content = Column(Text, nullable=False)
    status = Column(String, default="Draft")
    approved_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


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
    reason: str = "Admission record created by authorized user."


class ReviewInput(BaseModel):
    decision: str
    comments: str = ""


class FollowUpInput(BaseModel):
    status: str
    notes: str = ""
    scheduled_date: Optional[date] = None


class DischargeApprovalInput(BaseModel):
    content: Optional[dict] = None


class CapacityEstimateInput(BaseModel):
    staffed_beds: int = Field(default=120, ge=1, le=5000)
    monthly_admissions: int = Field(default=420, ge=0, le=100000)
    eligible_admission_percent: float = Field(default=18, ge=0, le=100)
    assumed_los_reduction_days: float = Field(default=0.5, ge=0, le=30)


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
        if user.role not in VALID_ROLES:
            raise HTTPException(status_code=403, detail="Account role is not recognized")
        return user
    except (JWTError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid or expired token")


def require_roles(*allowed_roles):
    def role_guard(user=Depends(get_current_user)):
        if user.role not in allowed_roles:
            raise HTTPException(status_code=403, detail="Your role does not have permission for this action")
        return user

    return role_guard


def record_admission_audit(
    db,
    admission_id,
    user,
    action,
    reason,
    details=None,
):
    db.add(AdmissionAuditEvent(
        admission_id=admission_id,
        actor_user_id=user.id,
        actor_name=user.name,
        actor_role=user.role,
        action=action,
        reason=reason,
        details=json.dumps(details or {}, ensure_ascii=False),
    ))


def admission_audit_payload(event):
    return {
        "id": event.id,
        "actor_name": event.actor_name,
        "actor_role": event.actor_role,
        "action": event.action,
        "reason": event.reason,
        "occurred_at": event.occurred_at.isoformat() + "Z",
        "details": json.loads(event.details),
    }


FEATURE_COLUMNS = [
    "age", "gender", "previous_admissions", "medication_count",
    "medication_changes", "length_of_stay", "diagnosis", "department",
]
MODEL_PATH = os.getenv("MODEL_PATH", "./models/readmission_model.joblib")
MODEL_VERSION = "logistic-regression-patient-split-v2"
AGE_MIDPOINTS = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
    "[40-50)": 45, "[50-60)": 55, "[60-70)": 65,
    "[70-80)": 75, "[80-90)": 85, "[90-100)": 95,
}


@lru_cache(maxsize=1)
def load_uci_records():
    try:
        from ucimlrepo import fetch_ucirepo
        return fetch_ucirepo(id=296).data.original.copy()
    except Exception as exc:
        raise RuntimeError(
            "The UCI Diabetes 130-US Hospitals dataset is unavailable. "
            "Install dependencies and provide network access, then restart the application."
        ) from exc


def _column(data, source, alternate, default):
    if source in data:
        return data[source]
    if alternate in data:
        return data[alternate]
    return pd.Series(default, index=data.index)


def prepare_model_features(data):
    age = _column(data, "age", "age", 55)
    age_numeric = age.astype(str).map(AGE_MIDPOINTS)
    age_numeric = age_numeric.fillna(pd.to_numeric(age, errors="coerce")).fillna(55)
    gender = _column(data, "gender", "gender", "Unknown").replace("Unknown/Invalid", np.nan)
    diagnosis = _column(data, "diag_1", "diagnosis", "Unknown").replace(["?", "nan", "None"], np.nan).fillna("Unknown").astype(str)
    department = _column(data, "medical_specialty", "department", "Not specified").replace(["?", "nan", "None"], np.nan).fillna("Not specified").astype(str)
    gender = gender.replace(["?", "nan", "None"], np.nan).fillna("Unknown").astype(str)
    previous_admissions = pd.to_numeric(
        _column(data, "number_inpatient", "previous_admissions", 0), errors="coerce"
    ).fillna(0)
    medication_count = pd.to_numeric(
        _column(data, "num_medications", "medication_count", 0), errors="coerce"
    ).fillna(0)
    length_of_stay = pd.to_numeric(
        _column(data, "time_in_hospital", "length_of_stay", 1), errors="coerce"
    ).fillna(1)
    medication_change = _column(data, "change", "medication_changes", "No")
    medication_change = medication_change.map(
        lambda value: int(str(value).strip().lower() in ("ch", "1", "true"))
    )
    return pd.DataFrame({
        "age": pd.to_numeric(age_numeric, errors="coerce"),
        "gender": gender,
        "previous_admissions": previous_admissions,
        "medication_count": medication_count,
        "medication_changes": medication_change,
        "length_of_stay": length_of_stay,
        "diagnosis": diagnosis,
        "department": department,
    }, index=data.index)[FEATURE_COLUMNS]


def train_model():
    os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)
    records = load_uci_records()
    features = prepare_model_features(records)
    target = records["readmitted"].eq("<30").astype(int)
    groups = records["patient_nbr"].astype(str)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_indices, test_indices = next(split.split(features, target, groups))
    x_train, x_test = features.iloc[train_indices], features.iloc[test_indices]
    y_train, y_test = target.iloc[train_indices], target.iloc[test_indices]

    numeric = [c for c in FEATURE_COLUMNS if c not in ("gender", "diagnosis", "department")]
    categorical = ["gender", "diagnosis", "department"]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    model = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=500, class_weight="balanced", random_state=42, solver="liblinear"
        )),
    ])
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predicted = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
    metrics = {
        "model_version": MODEL_VERSION,
        "validation_method": "20% patient-group holdout; patient identifiers excluded from features",
        "threshold": 0.5,
        "train_encounters": int(len(train_indices)),
        "test_encounters": int(len(test_indices)),
        "train_patients": int(groups.iloc[train_indices].nunique()),
        "test_patients": int(groups.iloc[test_indices].nunique()),
        "positive_rate": round(float(y_test.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probabilities)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, predicted)), 4),
        "precision": round(float(precision_score(y_test, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predicted, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_test, probabilities)), 4),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
        "clinical_validation": False,
    }
    transformed_train = model.named_steps["preprocess"].transform(x_train)
    reference = np.asarray(transformed_train.mean(axis=0)).ravel()
    bundle = {"version": MODEL_VERSION, "model": model, "metrics": metrics, "reference": reference}
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def load_model_bundle():
    if os.path.exists(MODEL_PATH):
        stored = joblib.load(MODEL_PATH)
        if isinstance(stored, dict) and stored.get("version") == MODEL_VERSION:
            return stored
    return train_model()


model_bundle = load_model_bundle()
ml_model = model_bundle["model"]
MODEL_EVALUATION = model_bundle["metrics"]


def model_input_for_patient(patient, diagnosis):
    return pd.DataFrame([{
        "age": patient.age,
        "gender": patient.gender,
        "previous_admissions": patient.previous_admissions,
        "medication_count": patient.medication_count,
        "medication_changes": patient.medication_changes,
        "length_of_stay": patient.length_of_stay,
        "diagnosis": diagnosis,
        "department": patient.department,
    }], columns=FEATURE_COLUMNS)


def risk_category(probability):
    if probability >= 0.8:
        return "Critical"
    if probability >= 0.6:
        return "High"
    if probability >= 0.3:
        return "Medium"
    return "Low"


def explain_prediction(features):
    preprocessor = ml_model.named_steps["preprocess"]
    classifier = ml_model.named_steps["classifier"]
    transformed = preprocessor.transform(features)
    values = np.asarray(transformed.toarray() if hasattr(transformed, "toarray") else transformed).ravel()
    contributions = (values - model_bundle["reference"]) * classifier.coef_[0]
    expanded_names = preprocessor.get_feature_names_out()
    grouped = {}
    for name, contribution in zip(expanded_names, contributions):
        raw_name = name.split("__", 1)[-1]
        source = next(
            (column for column in FEATURE_COLUMNS
             if raw_name == column or raw_name.startswith(f"{column}_")),
            raw_name,
        )
        grouped[source] = grouped.get(source, 0.0) + float(contribution)

    labels = {
        "age": "Age",
        "gender": "Gender",
        "previous_admissions": "Previous inpatient visits",
        "medication_count": "Medication count",
        "medication_changes": "Medication changes",
        "length_of_stay": "Length of stay",
        "diagnosis": "Primary diagnosis",
        "department": "Department",
    }
    row = features.iloc[0]
    ranked = sorted(grouped.items(), key=lambda item: abs(item[1]), reverse=True)[:5]
    return [{
        "name": labels.get(name, name.replace("_", " ").title()),
        "value": str(row[name]),
        "contribution_log_odds": round(contribution, 4),
        "direction": "increases" if contribution > 0 else "decreases",
    } for name, contribution in ranked if abs(contribution) > 1e-8]


def seed_demo(db):
    if db.query(User).count() == 0:
        password = bcrypt.hashpw(b"demo1234", bcrypt.gensalt()).decode()
        for name, email, role in [
            ("Dr. Maya Chen", "clinician@carebridge.health", ROLE_CLINICIAN),
            ("Alex Morgan", "coordinator@carebridge.health", ROLE_COORDINATOR),
            ("Jordan Lee", "analyst@carebridge.health", ROLE_ANALYST),
            ("Sam Taylor", "admin@carebridge.health", ROLE_ADMINISTRATOR),
        ]:
            db.add(User(name=name, email=email, password_hash=password, role=role))
    elif not db.query(User).filter(User.email == "analyst@carebridge.health").first():
        password = bcrypt.hashpw(b"demo1234", bcrypt.gensalt()).decode()
        db.add(User(
            name="Jordan Lee",
            email="analyst@carebridge.health",
            password_hash=password,
            role=ROLE_ANALYST,
        ))
    db.commit()

    if db.query(Patient).count() == 0:
        records = load_uci_records()
        records = records.drop_duplicates(subset=["patient_nbr"]).head(500)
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
                age=AGE_MIDPOINTS.get(str(row.get("age", "[50-60)")), 55),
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

    predictions_updated = False
    for admission in db.query(Admission).all():
        prediction = db.query(Prediction).filter(
            Prediction.admission_id == admission.id
        ).order_by(Prediction.id.desc()).first()
        if prediction and prediction.model_version == MODEL_VERSION:
            continue
        patient = db.get(Patient, admission.patient_id)
        features = model_input_for_patient(patient, admission.diagnosis)
        probability = float(ml_model.predict_proba(features)[0][1])
        if prediction:
            prediction.probability = probability
            prediction.risk_category = risk_category(probability)
            prediction.model_version = MODEL_VERSION
        else:
            db.add(Prediction(admission_id=admission.id, probability=probability,
                              risk_category=risk_category(probability), model_version=MODEL_VERSION))
        predictions_updated = True
    if predictions_updated:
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


@app.get("/api/v1/operations/capacity-demo")
def capacity_demo(user=Depends(require_roles(*OPERATIONS_ROLES))):
    return {
        "is_synthetic_demo": True,
        "assumptions": CAPACITY_DEFAULTS,
        "notice": (
            "Illustrative planning scenario only. These defaults are synthetic assumptions, "
            "not observed hospital data or a forecast."
        ),
    }


@app.post("/api/v1/operations/capacity-demo/estimate")
def estimate_capacity_impact(
    payload: CapacityEstimateInput,
    user=Depends(require_roles(*OPERATIONS_ROLES)),
):
    horizon = CAPACITY_DEFAULTS["planning_horizon_days"]
    eligible_admissions = (
        payload.monthly_admissions * payload.eligible_admission_percent / 100
    )
    bed_days_released = eligible_admissions * payload.assumed_los_reduction_days
    bed_equivalent = bed_days_released / horizon
    capacity_percent = bed_equivalent / payload.staffed_beds * 100
    return {
        "is_synthetic_demo": True,
        "assumptions": {
            **payload.model_dump(),
            "planning_horizon_days": horizon,
        },
        "estimated_eligible_admissions": round(eligible_admissions, 2),
        "estimated_bed_days_released": round(bed_days_released, 2),
        "estimated_bed_equivalent_capacity": round(bed_equivalent, 2),
        "staffed_bed_capacity_percent": round(capacity_percent, 2),
        "notice": (
            "Arithmetic scenario, not an outcome forecast. Assumes the same LOS reduction "
            "for every eligible admission, a 30-day horizon, and no demand, case-mix, "
            "readmission, or operational constraints."
        ),
    }


@app.get("/api/v1/operations/capacity-demo/admissions")
def capacity_demo_admissions(
    user=Depends(require_roles(*CLINICAL_READ_ROLES)),
):
    return {
        "is_synthetic_demo": True,
        "admissions": synthetic_capacity_admissions(),
    }


@app.get("/api/v1/auth/me")
def me(user=Depends(get_current_user)):
    return {"id": user.id, "name": user.name, "email": user.email, "role": user.role}


@app.get("/api/v1/patients")
def patients(
    search: str = "",
    department: str = "",
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_READ_ROLES)),
):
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
def create_patient(
    payload: PatientInput,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_WRITE_ROLES)),
):
    if db.query(Patient).filter(Patient.external_id == payload.external_id).first():
        raise HTTPException(status_code=409, detail="Patient ID already exists")
    patient = Patient(**payload.model_dump())
    db.add(patient)
    db.commit()
    db.refresh(patient)
    return {"id": patient.id, "external_id": patient.external_id, "name": patient.name}


@app.get("/api/v1/patients/{patient_id}")
def patient_detail(
    patient_id: int,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_READ_ROLES)),
):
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
async def upload_csv(
    file: UploadFile = File(...),
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_WRITE_ROLES)),
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted")
    content = await file.read()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="CSV files must be 5 MB or smaller")
    try:
        data = pd.read_csv(pd.io.common.BytesIO(content), dtype={"patient_id": str})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {exc}") from exc
    data.columns = [str(column).strip().lower() for column in data.columns]
    required = {"patient_id", "name", "age", "gender", "department", "diagnosis"}
    missing = required - set(data.columns)
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing columns: {', '.join(sorted(missing))}")

    parsed_rows = []
    errors = []
    for row_number, (_, row) in enumerate(data.iterrows(), start=2):
        patient_id = str(row["patient_id"]).strip()
        if not patient_id or patient_id.lower() in ("nan", "none"):
            errors.append(f"Row {row_number}: patient_id is required")
            continue
        try:
            def parse_integer(column, default):
                raw = row.get(column, default)
                if pd.isna(raw) or raw == "":
                    raw = default
                numeric_value = float(raw)
                if not numeric_value.is_integer():
                    raise ValueError
                return int(numeric_value)

            values = {
                "age": parse_integer("age", 0),
                "previous_admissions": parse_integer("previous_admissions", 0),
                "previous_readmissions": parse_integer("previous_readmissions", 0),
                "medication_count": parse_integer("medication_count", 0),
                "medication_changes": parse_integer("medication_changes", 0),
                "length_of_stay": parse_integer("length_of_stay", 1),
            }
        except (TypeError, ValueError):
            errors.append(f"Row {row_number}: age and count fields must be whole numbers")
            continue
        if not 0 <= values["age"] <= 120 or values["length_of_stay"] < 1 or any(
            value < 0 for key, value in values.items() if key != "age"
        ):
            errors.append(f"Row {row_number}: age or count values are out of range")
            continue
        text_values = {
            key: str(row[key]).strip()
            for key in ("name", "gender", "department", "diagnosis")
        }
        if any(not value or value.lower() in ("nan", "none") for value in text_values.values()):
            errors.append(f"Row {row_number}: name, gender, department, and diagnosis are required")
            continue
        parsed_rows.append((patient_id, text_values, values))

    if errors:
        raise HTTPException(status_code=400, detail={"message": "CSV validation failed", "errors": errors[:20]})
    if not parsed_rows:
        raise HTTPException(status_code=400, detail="CSV contains no patient records")

    added = 0
    skipped = 0
    seen = set()
    for patient_id, text_values, values in parsed_rows:
        if patient_id in seen or db.query(Patient).filter(Patient.external_id == patient_id).first():
            skipped += 1
            continue
        seen.add(patient_id)
        patient = Patient(
            external_id=patient_id,
            name=text_values["name"],
            gender=text_values["gender"],
            department=text_values["department"],
            diagnoses=text_values["diagnosis"],
            follow_up_required="Yes",
            **values,
        )
        db.add(patient)
        db.flush()
        admission = Admission(
            patient_id=patient.id,
            diagnosis=text_values["diagnosis"],
            discharge_disposition="Not recorded",
            observed_readmission=OUTCOME_UNKNOWN,
        )
        db.add(admission)
        db.flush()
        features = model_input_for_patient(patient, admission.diagnosis)
        probability = float(ml_model.predict_proba(features)[0][1])
        category = risk_category(probability)
        db.add(Prediction(
            admission_id=admission.id,
            probability=probability,
            risk_category=category,
            model_version=MODEL_VERSION,
        ))
        if patient.previous_admissions >= 3:
            intervention_type = "Early follow-up assessment"
            reason = "Multiple prior inpatient visits warrant clinician review and early follow-up."
        elif patient.medication_changes > 0:
            intervention_type = "Medication reconciliation review"
            reason = "Reported medication changes should be checked by an authorized clinician."
        elif patient.length_of_stay >= 7:
            intervention_type = "Additional discharge support assessment"
            reason = "A longer stay may warrant additional transition-of-care support."
        else:
            intervention_type = "Follow-up appointment coordination"
            reason = "Confirm a post-discharge appointment with the care team."
        intervention = Intervention(
            admission_id=admission.id,
            intervention_type=intervention_type,
            reason=reason,
            priority="High" if category in ("High", "Critical") else "Normal",
            status="Pending review",
            due_date=date.today() + timedelta(days=7),
        )
        db.add(intervention)
        record_admission_audit(
            db,
            admission.id,
            user,
            "Admission imported",
            "A validated CSV row created this admission.",
            {"source": "CSV import"},
        )
        record_admission_audit(
            db,
            admission.id,
            user,
            "Risk estimate generated",
            "The risk estimate was generated when the validated admission was imported.",
            {"model_version": MODEL_VERSION, "probability": round(probability, 6)},
        )
        record_admission_audit(
            db,
            admission.id,
            user,
            "Recommendation created",
            reason,
            {"intervention_type": intervention.intervention_type},
        )
        added += 1
    db.commit()
    return {"added": added, "skipped": skipped, "rows": len(data)}


@app.post("/api/v1/admissions")
def create_admission(
    payload: AdmissionInput,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_WRITE_ROLES)),
):
    if not db.get(Patient, payload.patient_id):
        raise HTTPException(status_code=404, detail="Patient not found")
    admission = Admission(**payload.model_dump(exclude={"reason"}))
    db.add(admission)
    db.flush()
    record_admission_audit(
        db,
        admission.id,
        user,
        "Admission created",
        payload.reason.strip() or "Admission record created by authorized user.",
        {"diagnosis": admission.diagnosis},
    )
    db.commit()
    db.refresh(admission)
    return {"id": admission.id}


@app.post("/api/v1/predictions/score/{admission_id}")
def score_admission(
    admission_id: int,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_WRITE_ROLES)),
):
    admission = db.get(Admission, admission_id)
    if not admission:
        raise HTTPException(status_code=404, detail="Admission not found")
    patient = db.get(Patient, admission.patient_id)
    features = model_input_for_patient(patient, admission.diagnosis)
    probability = float(ml_model.predict_proba(features)[0][1])
    prediction = Prediction(admission_id=admission_id, probability=probability,
                            risk_category=risk_category(probability), model_version=MODEL_VERSION)
    db.add(prediction)
    record_admission_audit(
        db,
        admission.id,
        user,
        "Risk estimate generated",
        "An authorized user requested a new risk estimate for this admission.",
        {
            "model_version": MODEL_VERSION,
            "probability": round(probability, 6),
            "risk_category": prediction.risk_category,
        },
    )
    db.commit()
    db.refresh(prediction)
    return prediction_payload(prediction, patient, admission)


def prediction_payload(prediction, patient, admission):
    features = model_input_for_patient(patient, admission.diagnosis)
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
        "factors": explain_prediction(features),
        "explanation_method": "Logistic-regression feature contributions relative to training-set mean",
        "explanation_caveat": "Contributions describe model influence, not causation.",
    }


@app.get("/api/v1/predictions")
def predictions(db=Depends(get_db), user=Depends(require_roles(*CLINICAL_READ_ROLES))):
    rows = []
    for prediction in db.query(Prediction).order_by(Prediction.probability.desc()).all():
        admission = db.get(Admission, prediction.admission_id)
        patient = db.get(Patient, admission.patient_id)
        rows.append(prediction_payload(prediction, patient, admission))
    return rows


@app.get("/api/v1/ai/status")
def local_ai_status(user=Depends(get_current_user)):
    return get_local_ai_status()


@app.get("/api/v1/predictions/{prediction_id}")
def prediction_detail(
    prediction_id: int,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_READ_ROLES)),
):
    prediction = db.get(Prediction, prediction_id)
    if not prediction:
        raise HTTPException(status_code=404, detail="Prediction not found")
    admission = db.get(Admission, prediction.admission_id)
    patient = db.get(Patient, admission.patient_id)
    return prediction_payload(prediction, patient, admission)


@app.get("/api/v1/interventions")
def interventions(db=Depends(get_db), user=Depends(require_roles(*CLINICAL_READ_ROLES))):
    rows = []
    for intervention in db.query(Intervention).all():
        admission = db.get(Admission, intervention.admission_id)
        patient = db.get(Patient, admission.patient_id)
        prediction = db.query(Prediction).filter(Prediction.admission_id == admission.id).order_by(Prediction.id.desc()).first()
        followup = db.query(FollowUp).filter(FollowUp.intervention_id == intervention.id).first()
        rows.append({
            "id": intervention.id, "admission_id": admission.id,
            "patient_id": patient.external_id, "patient_name": patient.name,
            "department": patient.department, "risk": round(prediction.probability * 100) if prediction else 0,
            "risk_category": prediction.risk_category if prediction else "Low",
            "intervention_type": intervention.intervention_type, "reason": intervention.reason,
            "priority": intervention.priority, "status": intervention.status,
            "due_date": str(intervention.due_date) if intervention.due_date else None,
            "followup_status": followup.status if followup else "Pending",
            "factors": prediction_payload(prediction, patient, admission)["factors"] if prediction else [],
        })
    return sorted(rows, key=lambda r: r["risk"], reverse=True)


@app.get("/api/v1/admissions/{admission_id}/audit")
def admission_audit(
    admission_id: int,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_READ_ROLES)),
):
    if not db.get(Admission, admission_id):
        raise HTTPException(status_code=404, detail="Admission not found")
    events = db.query(AdmissionAuditEvent).filter(
        AdmissionAuditEvent.admission_id == admission_id
    ).order_by(AdmissionAuditEvent.occurred_at, AdmissionAuditEvent.id).all()
    return [admission_audit_payload(event) for event in events]


@app.post("/api/v1/interventions/{intervention_id}/explain-ai")
def explain_intervention_with_ai(
    intervention_id: int,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_READ_ROLES)),
):
    intervention = db.get(Intervention, intervention_id)
    if not intervention:
        raise HTTPException(status_code=404, detail="Intervention not found")
    admission = db.get(Admission, intervention.admission_id)
    patient = db.get(Patient, admission.patient_id)
    prediction = db.query(Prediction).filter(
        Prediction.admission_id == admission.id
    ).order_by(Prediction.id.desc()).first()
    if not prediction:
        raise HTTPException(status_code=409, detail="No risk prediction is available to explain")

    factors = prediction_payload(prediction, patient, admission)["factors"]
    context = {
        "estimated_readmission_risk_percent": round(prediction.probability * 100),
        "risk_category": prediction.risk_category,
        "existing_intervention": intervention.intervention_type,
        "intervention_status": intervention.status,
        "model_factors": [
            {
                "name": factor["name"],
                "value": factor["value"],
                "direction": factor["direction"],
                "contribution_log_odds": factor["contribution_log_odds"],
            }
            for factor in factors
        ],
    }
    explanation = generate_local_ai_text(
        "Explain the supplied Logistic Regression readmission estimate in plain English. "
        "Return exactly two factual sentences: state the estimated risk and category, then "
        "describe how the supplied factors influence the model's estimate and name the listed "
        "intervention with its current status verbatim. Factors are model contributions, not "
        "causes or certainty about an outcome. Do not imply an intervention is active, approved, "
        "completed, or in place unless the supplied status says so. Do not suggest, recommend, "
        "or request any action or adjustment; use only the supplied facts.",
        json.dumps(context, ensure_ascii=False),
        max_tokens=110,
    )
    return {
        "explanation": explanation,
        "model": OLLAMA_MODEL,
        "note": (
            "AI-generated explanation. Model contributions are not causes or certainty; "
            "verify the factors and intervention status before use."
        ),
    }


@app.post("/api/v1/reviews")
def create_review(
    payload: dict,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_WRITE_ROLES)),
):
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
    record_admission_audit(
        db,
        intervention.admission_id,
        user,
        "Clinician review recorded",
        (payload.get("comments") or "").strip()
        or f"The clinician recorded the decision '{decision}'.",
        {
            "intervention_id": intervention.id,
            "decision": decision,
            "resulting_status": intervention.status,
        },
    )
    if decision in ("approved", "modified"):
        if not db.query(FollowUp).filter(FollowUp.intervention_id == intervention.id).first():
            db.add(FollowUp(intervention_id=intervention.id, status="Pending",
                            scheduled_date=date.today() + timedelta(days=7)))
            record_admission_audit(
                db,
                intervention.admission_id,
                user,
                "Follow-up created",
                "A follow-up was created after the clinician approved the recommendation.",
                {"intervention_id": intervention.id},
            )
    db.commit()
    return {"id": review.id, "decision": decision, "status": intervention.status}


@app.get("/api/v1/followups")
def followups(db=Depends(get_db), user=Depends(require_roles(*CLINICAL_READ_ROLES))):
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
def update_followup(
    followup_id: int,
    payload: FollowUpInput,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_READ_ROLES)),
):
    followup = db.get(FollowUp, followup_id)
    if not followup:
        raise HTTPException(status_code=404, detail="Follow-up not found")
    previous_status = followup.status
    followup.status = payload.status
    followup.notes = payload.notes
    if payload.scheduled_date:
        followup.scheduled_date = payload.scheduled_date
    if payload.status == "Completed":
        followup.completed_date = date.today()
    intervention = db.get(Intervention, followup.intervention_id)
    record_admission_audit(
        db,
        intervention.admission_id,
        user,
        "Follow-up updated",
        payload.notes.strip()
        or f"Follow-up status changed from '{previous_status}' to '{followup.status}'.",
        {
            "followup_id": followup.id,
            "previous_status": previous_status,
            "new_status": followup.status,
        },
    )
    db.commit()
    return {"id": followup.id, "status": followup.status}


@app.get("/api/v1/analytics/overview")
def analytics(db=Depends(get_db), user=Depends(require_roles(*ANALYTICS_ROLES))):
    admissions = db.query(Admission).all()
    latest_predictions = []
    department_data = {}
    for admission in admissions:
        patient = db.get(Patient, admission.patient_id)
        prediction = db.query(Prediction).filter(
            Prediction.admission_id == admission.id
        ).order_by(Prediction.id.desc()).first()
        if prediction:
            latest_predictions.append(prediction)
        department = department_data.setdefault(patient.department, {
            "department": patient.department,
            "encounters": 0,
            "observed_count": 0,
            "observed_readmissions": 0,
            "predicted_probability_sum": 0.0,
            "predicted_count": 0,
        })
        department["encounters"] += 1
        if admission.observed_readmission in (0, 1):
            department["observed_count"] += 1
            department["observed_readmissions"] += admission.observed_readmission
        if prediction:
            department["predicted_count"] += 1
            department["predicted_probability_sum"] += prediction.probability

    department_trends = []
    for values in department_data.values():
        department_trends.append({
            "department": values["department"],
            "encounters": values["encounters"],
            "observed_readmissions": values["observed_readmissions"],
            "observed_rate": round(
                values["observed_readmissions"] / values["observed_count"] * 100, 1
            ) if values["observed_count"] else None,
            "observed_count": values["observed_count"],
            "predicted_rate": round(
                values["predicted_probability_sum"] / values["predicted_count"] * 100, 1
            ) if values["predicted_count"] else None,
            "predicted_count": values["predicted_count"],
        })

    predictions = latest_predictions
    high_risk = sum(1 for p in predictions if p.risk_category in ("High", "Critical"))
    interventions = db.query(Intervention).all()
    approved = sum(1 for i in interventions if i.status in ("Approved", "Completed"))
    followups = db.query(FollowUp).all()
    completed = sum(1 for f in followups if f.status == "Completed")
    observed_admissions = [a for a in admissions if a.observed_readmission in (0, 1)]
    observed = sum(a.observed_readmission for a in observed_admissions)
    return {
        "total_discharges": len(admissions),
        "high_risk": high_risk,
        "pending_reviews": sum(1 for i in interventions if i.status == "Pending review"),
        "approved_interventions": approved,
        "completed_followups": completed,
        "completion_rate": round(completed / len(followups) * 100) if followups else 0,
        "observed_readmission_rate": round(observed / len(observed_admissions) * 100) if observed_admissions else None,
        "observed_outcome_count": len(observed_admissions),
        "risk_distribution": [
            {"name": category, "value": sum(1 for p in predictions if p.risk_category == category)}
            for category in ("Critical", "High", "Medium", "Low")
        ],
        "department_trends": sorted(department_trends, key=lambda row: row["department"]),
    }


@app.get("/api/v1/analytics/model-performance")
def model_performance(user=Depends(require_roles(*ANALYTICS_ROLES))):
    return MODEL_EVALUATION


def discharge_summary_payload(summary):
    return {
        "id": summary.id,
        "admission_id": summary.admission_id,
        "status": summary.status,
        "content": json.loads(summary.content),
        "approved_by": summary.approved_by,
        "created_at": summary.created_at.isoformat() if summary.created_at else None,
    }


@app.get("/api/v1/discharge/admissions")
def discharge_admissions(
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_WRITE_ROLES)),
):
    result = []
    for admission in db.query(Admission).order_by(Admission.id.desc()).all():
        patient = db.get(Patient, admission.patient_id)
        summary = db.query(DischargeSummary).filter(
            DischargeSummary.admission_id == admission.id
        ).order_by(DischargeSummary.id.desc()).first()
        result.append({
            "admission_id": admission.id,
            "patient_id": patient.external_id,
            "patient_name": patient.name,
            "diagnosis": admission.diagnosis,
            "discharge_date": admission.discharge_date.isoformat() if admission.discharge_date else None,
            "summary_status": summary.status if summary else "Not generated",
        })
    return result


@app.post("/api/v1/discharge/{admission_id}/generate")
def generate_discharge_summary(
    admission_id: int,
    language: str = "en",
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_WRITE_ROLES)),
):
    if language not in LANGUAGES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported language. Choose one of: {', '.join(LANGUAGES)}",
        )
    admission = db.get(Admission, admission_id)
    if not admission:
        raise HTTPException(status_code=404, detail="Admission not found")
    patient = db.get(Patient, admission.patient_id)
    approved_interventions = db.query(Intervention).filter(
        Intervention.admission_id == admission.id,
        Intervention.status == "Approved",
    ).all()
    translation = DISCHARGE_COPY[language]
    follow_up_details = []
    for intervention in approved_interventions:
        followup = db.query(FollowUp).filter(
            FollowUp.intervention_id == intervention.id
        ).first()
        follow_up_details.append({
            "activity": translation["activities"].get(
                intervention.intervention_type, translation["follow_up_generic"]
            ),
            "scheduled_date": followup.scheduled_date.isoformat()
            if followup and followup.scheduled_date else "",
        })
    follow_up_text = [translation["follow_up_intro"]] if follow_up_details else [
        translation["follow_up_unknown"]
    ]
    for item in follow_up_details:
        activity = item["activity"]
        if item["scheduled_date"]:
            activity += f" — {item['scheduled_date']}"
        follow_up_text.append(activity)
        if not item["scheduled_date"]:
            follow_up_text.append(translation["follow_up_date_unknown"])
    content = {
        "language": language,
        "language_name": LANGUAGES[language],
        "labels": translation["labels"],
        "intro": translation["intro"],
        "patient": patient.name,
        "patient_id": patient.external_id,
        "admission_reason": admission.diagnosis,
        "diagnosis": admission.diagnosis,
        "diagnosis_note": translation["diagnosis_note"],
        "discharge_date": admission.discharge_date.isoformat()
        if admission.discharge_date else translation["date_unknown"],
        "medication_information": translation["medication_unknown"].format(
            count=patient.medication_count
        ),
        "follow_up_arrangements": follow_up_text,
        "care_instructions": translation["care_instructions"],
        "warning_signs": translation["warning_signs"],
        "contact_information": translation["contact_unknown"],
        "review_notice": translation["review_notice"],
    }
    summary = DischargeSummary(
        admission_id=admission.id,
        content=json.dumps(content),
        status="Draft",
    )
    db.add(summary)
    db.flush()
    record_admission_audit(
        db,
        admission.id,
        user,
        "Discharge draft generated",
        "The clinician requested a discharge instruction draft using recorded admission details.",
        {"summary_id": summary.id, "language": language, "status": summary.status},
    )
    db.commit()
    db.refresh(summary)
    return discharge_summary_payload(summary)


@app.get("/api/v1/discharge/{admission_id}")
def get_discharge_summary(
    admission_id: int,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_WRITE_ROLES)),
):
    summary = db.query(DischargeSummary).filter(
        DischargeSummary.admission_id == admission_id
    ).order_by(DischargeSummary.id.desc()).first()
    return {"summary": discharge_summary_payload(summary) if summary else None}


@app.post("/api/v1/discharge/summaries/{summary_id}/approve")
def approve_discharge_summary(
    summary_id: int,
    payload: DischargeApprovalInput,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_WRITE_ROLES)),
):
    summary = db.get(DischargeSummary, summary_id)
    if not summary:
        raise HTTPException(status_code=404, detail="Discharge summary not found")
    if summary.status != "Draft":
        raise HTTPException(status_code=409, detail="Only draft summaries can be approved")
    if payload.content is not None:
        summary.content = json.dumps(payload.content)
    summary.status = "Approved"
    summary.approved_by = user.id
    record_admission_audit(
        db,
        summary.admission_id,
        user,
        "Discharge instructions approved",
        "The clinician reviewed and approved the discharge instructions.",
        {"summary_id": summary.id, "status": summary.status},
    )
    db.commit()
    db.refresh(summary)
    return discharge_summary_payload(summary)


def synthetic_discharge_summary_payload(summary):
    return {
        "id": summary.id,
        "scenario_id": summary.scenario_id,
        "status": summary.status,
        "content": json.loads(summary.content),
        "approved_by": summary.approved_by,
        "created_at": summary.created_at.isoformat() if summary.created_at else None,
    }


@app.get("/api/v1/discharge/demo/scenarios")
def list_synthetic_discharge_scenarios(
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_READ_ROLES)),
):
    result = []
    for scenario in synthetic_discharge_scenarios():
        summary = db.query(SyntheticDischargeSummary).filter(
            SyntheticDischargeSummary.scenario_id == scenario["scenario_id"]
        ).order_by(SyntheticDischargeSummary.id.desc()).first()
        result.append({
            **scenario,
            "summary_status": summary.status if summary else "Not generated",
        })
    return result


@app.get("/api/v1/discharge/demo/scenarios/{scenario_id}")
def get_synthetic_discharge_draft(
    scenario_id: str,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_READ_ROLES)),
):
    if scenario_id not in SYNTHETIC_DISCHARGE_SCENARIOS:
        raise HTTPException(status_code=404, detail="Synthetic demo scenario not found")
    summary = db.query(SyntheticDischargeSummary).filter(
        SyntheticDischargeSummary.scenario_id == scenario_id
    ).order_by(SyntheticDischargeSummary.id.desc()).first()
    return {
        "summary": synthetic_discharge_summary_payload(summary) if summary else None
    }


def build_synthetic_discharge_content(scenario_id, language):
    if language not in LANGUAGES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported language. Choose one of: {', '.join(LANGUAGES)}",
        )
    scenario = SYNTHETIC_DISCHARGE_SCENARIOS.get(scenario_id)
    if not scenario:
        raise HTTPException(status_code=404, detail="Synthetic demo scenario not found")

    translation = DISCHARGE_COPY[language]
    demo_translation = SYNTHETIC_DISCHARGE_COPY[language]
    diagnosis = scenario["diagnoses"][language]
    follow_up_date = (
        date.today() + timedelta(days=scenario["follow_up_days"])
    ).isoformat()
    return {
        "is_synthetic_demo": True,
        "synthetic_notice": demo_translation["notice"],
        "language": language,
        "language_name": LANGUAGES[language],
        "labels": translation["labels"],
        "intro": translation["intro"],
        "patient": scenario["patient_name"],
        "patient_id": scenario["patient_id"],
        "department": scenario["department"],
        "admission_reason": diagnosis,
        "diagnosis": diagnosis,
        "discharge_date": (
            date.today() - timedelta(days=1)
        ).isoformat(),
        "medication_information": demo_translation["medications"].format(
            medications=", ".join(scenario["medications"])
        ),
        "follow_up_arrangements": [
            demo_translation["follow_up_title"],
            (
                f"{translation['activities'][scenario['follow_up_activity']]} "
                f"— {follow_up_date}"
            ),
        ],
        "care_instructions": translation["care_instructions"],
        "warning_signs": translation["warning_signs"],
        "contact_information": demo_translation["contact"],
        "review_notice": translation["review_notice"],
    }


def save_synthetic_discharge_draft(db, scenario_id, content):
    summary = SyntheticDischargeSummary(
        scenario_id=scenario_id,
        content=json.dumps(content),
        status="Draft",
    )
    db.add(summary)
    db.commit()
    db.refresh(summary)
    return synthetic_discharge_summary_payload(summary)


@app.post("/api/v1/discharge/demo/scenarios/{scenario_id}/generate")
def generate_synthetic_discharge_draft(
    scenario_id: str,
    language: str = "en",
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_WRITE_ROLES)),
):
    content = build_synthetic_discharge_content(scenario_id, language)
    return save_synthetic_discharge_draft(db, scenario_id, content)


@app.post("/api/v1/discharge/demo/scenarios/{scenario_id}/generate-ai")
def generate_synthetic_discharge_draft_with_ai(
    scenario_id: str,
    language: str = "en",
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_WRITE_ROLES)),
):
    content = build_synthetic_discharge_content(scenario_id, language)
    scenario = SYNTHETIC_DISCHARGE_SCENARIOS[scenario_id]
    facts = {
        "language": LANGUAGES[language],
        "diagnosis": content["diagnosis"],
        "medication_names": scenario["medications"],
        "follow_up_arrangements": content["follow_up_arrangements"],
        "discharge_date": content["discharge_date"],
    }
    content["ai_patient_summary"] = generate_local_ai_text(
        f"Write in {LANGUAGES[language]}. Format these fictional demo facts as exactly "
        "three short, neutral lines: diagnosis only; medication names only as a list; "
        "follow-up arrangement only. Use the supplied facts verbatim wherever possible. "
        "Do not describe what any medicine is used for or how to take it. Do not address "
        "the patient, give instructions, recommendations, medical advice, or add facts. "
        "Do not invent or translate drug names. Output no heading or extra text.",
        json.dumps(facts, ensure_ascii=False),
        max_tokens=180,
    )
    content["ai_generated"] = True
    content["ai_model"] = OLLAMA_MODEL
    return save_synthetic_discharge_draft(db, scenario_id, content)


@app.post("/api/v1/discharge/demo/summaries/{summary_id}/approve")
def approve_synthetic_discharge_draft(
    summary_id: int,
    payload: DischargeApprovalInput,
    db=Depends(get_db),
    user=Depends(require_roles(*CLINICAL_WRITE_ROLES)),
):
    summary = db.get(SyntheticDischargeSummary, summary_id)
    if not summary:
        raise HTTPException(status_code=404, detail="Synthetic demo draft not found")
    if summary.status != "Draft":
        raise HTTPException(status_code=409, detail="Only draft summaries can be approved")
    if payload.content is not None:
        summary.content = json.dumps(payload.content)
    summary.status = "Approved"
    summary.approved_by = user.id
    db.commit()
    db.refresh(summary)
    return synthetic_discharge_summary_payload(summary)
