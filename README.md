# CareBridge Readmission Intelligence

A full-stack hospital readmission risk and care coordination MVP built with React, FastAPI, SQLAlchemy, and scikit-learn.

## Run locally

```bash
cd backend
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

Demo accounts (all use password `demo1234`):

- Clinician: `clinician@carebridge.health`
- Care Coordinator: `coordinator@carebridge.health`
- Analyst: `analyst@carebridge.health`
- Administrator: `admin@carebridge.health`

The local backend uses SQLite by default and downloads the UCI Diabetes 130-US Hospitals dataset. It trains a Logistic Regression baseline using a patient-group holdout split, saves the model and validation metrics, and seeds up to 500 distinct dataset patients as demonstration encounters. It does not generate synthetic patient records.

## Authentication and role access

The API uses JWT bearer authentication (8-hour token lifetime) and enforces roles on the backend; hiding a page in the frontend is only a usability measure, not the security boundary.

- **Clinician:** patient and risk workflows, recommendations/reviews, and discharge drafting/approval.
- **Care Coordinator:** patient and risk/worklist read access plus follow-up management; no clinical approvals, patient imports, or discharge approval.
- **Analyst:** aggregate analytics and model metrics only; patient-level endpoints are denied.
- **Administrator:** access to all existing application operations.

The demo accounts are seeded locally and share a demo password. User provisioning and role changes are not currently exposed as an admin UI/API and these credentials are not for production use.

## Demo workflows

- **Patient CSV import:** Use **Patients → CSV template** for the supported columns, then upload it. Valid rows create a scored encounter and an intervention awaiting clinician review; duplicate patient IDs are skipped.
- **Risk explanation:** The worklist and clinician review show signed Logistic Regression feature contributions relative to the training-set mean. These describe model influence, not causation.
- **Evaluation:** The dashboard shows ROC-AUC, PR-AUC, recall, and balanced accuracy from a grouped holdout. The report is available at `http://localhost:8000/api/v1/analytics/model-performance` and is also stored with the model.
- **Department analytics:** Predicted rates and observed readmission rates are computed from recorded encounters. Imported encounters with no known outcome are excluded from observed-rate denominators.
- **Bed capacity planning:** The **Capacity planning** page starts with synthetic defaults (120 staffed beds, 420 admissions per 30 days, 18% potentially eligible, and an assumed 0.5-day length-of-stay change). It calculates `eligible admissions × assumed LOS reduction` as potential bed-days released, then divides by 30 for a bed-equivalent estimate. All assumptions are editable and the output is an illustrative scenario, not an observed result or forecast. Analysts can view this aggregate scenario, not admission-level data.
- **Admission audit trail:** The **Risk worklist → View trail** records the actor and role, action, UTC timestamp, reason, and event details for admission creation/import, risk scoring, clinician reviews, follow-up updates, and discharge draft/approval events. Existing records are not backfilled with invented history; their audit starts when actions are recorded after this feature is enabled. The Capacity planning page also contains separate fictional audit examples. This application log is an operational demo, not a tamper-proof or compliance-certified audit system.
- **Discharge instructions:** Use three fictional scenarios (diabetes, heart failure, pneumonia) only in this feature. Their examples are stored separately and do not enter the real-data worklist, model, or analytics. Generate a patient-friendly draft in English, Tamil, Malayalam, Hindi, Telugu, or Kannada, then review and approve it as a clinician. Medication doses are intentionally omitted. The translations are bundled locally and require clinician review.

## Local generative AI

The optional generative features use a local Ollama server; prompts and responses are not sent to a hosted AI service. The default model is `qwen2.5:3b`. Install Ollama, then download the model:

```powershell
ollama pull qwen2.5:3b
```

Keep Ollama running while CareBridge is in use. For a backend started directly on the host, the local endpoint is `http://127.0.0.1:11434`; these settings are listed in `.env.example`. Set `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, and optionally `OLLAMA_TIMEOUT_SECONDS` in the backend process environment to override them. For Docker Desktop, the backend is configured to reach host Ollama at `http://host.docker.internal:11434`.

The discharge page provides a local-AI draft plus the existing translated-template option. The clinician-review page can explain existing Logistic Regression factors and an already-created intervention. Ollama must be running with the configured model installed for these AI actions; there is no silent AI-to-template fallback. Generated text remains a draft and requires clinician review. The existing Logistic Regression model remains responsible for risk scoring.

See [the architecture abstract](docs/architecture-abstract.md) and [the model validation report](docs/model-validation.md) for implementation and evaluation details.

## Docker

```bash
docker compose up --build
```

Open `http://localhost:5173`. API documentation is available at `http://localhost:8000/docs`.

## Clinical use

This application is decision support only. It does not diagnose patients, prescribe medication, determine treatment, or independently authorize discharge. All recommendations require appropriate clinical review.
