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

Demo login:

- Email: `clinician@carebridge.health`
- Password: `demo1234`

The local backend uses SQLite by default and downloads the UCI Diabetes 130-US Hospitals dataset. It trains a Logistic Regression baseline using a patient-group holdout split, saves the model and validation metrics, and seeds up to 500 distinct dataset patients as demonstration encounters. It does not generate synthetic patient records.

## Demo workflows

- **Patient CSV import:** Use **Patients → CSV template** for the supported columns, then upload it. Valid rows create a scored encounter and an intervention awaiting clinician review; duplicate patient IDs are skipped.
- **Risk explanation:** The worklist and clinician review show signed Logistic Regression feature contributions relative to the training-set mean. These describe model influence, not causation.
- **Evaluation:** The dashboard shows ROC-AUC, PR-AUC, recall, and balanced accuracy from a grouped holdout. The report is available at `http://localhost:8000/api/v1/analytics/model-performance` and is also stored with the model.
- **Department analytics:** Predicted rates and observed readmission rates are computed from recorded encounters. Imported encounters with no known outcome are excluded from observed-rate denominators.
- **Discharge instructions:** Use three fictional scenarios (diabetes, heart failure, pneumonia) only in this feature. Their examples are stored separately and do not enter the real-data worklist, model, or analytics. Generate a patient-friendly draft in English, Tamil, Malayalam, Hindi, Telugu, or Kannada, then review and approve it as a clinician. Medication doses are intentionally omitted. The translations are bundled locally and require clinician review.

See [the architecture abstract](docs/architecture-abstract.md) and [the model validation report](docs/model-validation.md) for implementation and evaluation details.

## Docker

```bash
docker compose up --build
```

Open `http://localhost:5173`. API documentation is available at `http://localhost:8000/docs`.

## Clinical use

This application is decision support only. It does not diagnose patients, prescribe medication, determine treatment, or independently authorize discharge. All recommendations require appropriate clinical review.
