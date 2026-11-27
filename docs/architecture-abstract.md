# CareBridge Readmission Intelligence: Architecture Abstract

## Executive Summary

CareBridge Readmission Intelligence is a full-stack clinical decision-support MVP for organizing hospital discharge follow-up around estimated 30-day readmission risk. It combines patient and encounter records, a machine-learning scoring service, a prioritized coordination worklist, clinician review, follow-up tracking, and operational analytics in one browser-based application.

The application uses the UCI Diabetes 130-US Hospitals dataset for model training and demonstration records. The current data loader selects up to 500 distinct patient records for the local demo database and uses the dataset’s `<30` readmission outcome as the positive training label. Identifying names shown in the interface are display labels, not names supplied by the dataset. Demonstration thresholds and scores are not clinically validated. CareBridge is a prototype and must not be used to diagnose, prescribe, determine treatment, or make discharge decisions.

## Technology Innovations

The prototype connects a trained scikit-learn Logistic Regression pipeline to practical care-coordination steps. A shared preprocessing pipeline maps dataset and request features into model inputs, while storing each generated probability, risk category, model version, and timestamp. Illustrative risk bands make prioritization understandable; they are configurable in concept but require clinical calibration before real use.

The human-in-the-loop workflow keeps recommendations separate from active follow-up: clinicians can approve, modify, reject, or escalate an intervention, and only approved or modified interventions create a follow-up task. The interface brings risk summaries, department and patient information, review status, follow-up status, and aggregate analytics into one workflow.

Explanations currently displayed are prototype-level summaries derived from selected patient attributes and simple rules. Although SHAP is listed as a dependency in the project, the current application does not calculate SHAP values or validated per-prediction feature contributions. These summaries must not be interpreted as causal or model-faithful explanations; proper model-based explainability remains a required enhancement.

## System Design

The system is divided into three deployable layers:

1. **Frontend:** A React single-page application built with Vite, React Router, Axios, Recharts, and custom responsive CSS. It provides login, an overview dashboard, patient directory, risk worklist, clinician review, follow-up tracking, and analytics views. The Vite development server proxies `/api` requests to the backend.
2. **API and ML service:** A Python FastAPI application exposes versioned REST endpoints under `/api/v1`. Pydantic validates request bodies; SQLAlchemy maps application records; bcrypt hashes demo-user passwords; signed JWTs authenticate protected requests. The scikit-learn Logistic Regression pipeline is trained from the UCI data and loaded by the API to generate probabilities.
3. **Persistence and deployment:** SQLite is the local-development default. Docker Compose configures PostgreSQL for containerized deployment, with separate frontend and backend services and persistent database/model volumes. SQLAlchemy creates the application tables at startup.

Core records include users, patients, admissions, predictions, interventions, clinician reviews, and follow-ups. A prediction links to an admission; an intervention links to an admission; review decisions are recorded against interventions; approved interventions can create follow-up records. CSV upload, patient search, model scoring, analytics, and follow-up status endpoints support the demonstration workflow.

## Limitations and Next Steps

The current model is trained locally from the public dataset but has no completed held-out evaluation, calibration report, or clinical validation. Demo encounters use limited deduplicated records and are not a substitute for a representative hospital deployment. Before any real clinical use, the system needs data-governance and privacy review, rigorous patient-level validation, subgroup and calibration analysis, verified model-based explanations, secure production secrets and access controls, audit/retention policies, and clinical oversight of thresholds and workflows. Predictions and intervention suggestions remain advisory and require review by authorized healthcare professionals.
