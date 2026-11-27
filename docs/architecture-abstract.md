# CareBridge Readmission Intelligence: Architecture Abstract

## Executive Summary

CareBridge Readmission Intelligence is a full-stack clinical decision-support MVP for organizing hospital discharge follow-up around estimated 30-day readmission risk. It combines patient and encounter records, a machine-learning scoring service, a prioritized coordination worklist, clinician review, follow-up tracking, and operational analytics in one browser-based application.

The application uses the UCI Diabetes 130-US Hospitals dataset for model training and demonstration records. The current data loader selects up to 500 distinct patient records for the local demo database and uses the dataset’s `<30` readmission outcome as the positive training label. Identifying names shown in the interface are display labels, not names supplied by the dataset. Demonstration thresholds and scores are not clinically validated. CareBridge is a prototype and must not be used to diagnose, prescribe, determine treatment, or make discharge decisions.

## Technology Innovations

The prototype connects a trained scikit-learn Logistic Regression pipeline to practical care-coordination steps. A shared preprocessing pipeline maps dataset and request features into model inputs, while storing each generated probability, risk category, model version, and timestamp. Illustrative risk bands make prioritization understandable; they are configurable in concept but require clinical calibration before real use.

The human-in-the-loop workflow keeps recommendations separate from active follow-up: clinicians can approve, modify, reject, or escalate an intervention, and only approved or modified interventions create a follow-up task. CSV imports are validated, scored, and placed into pending clinician review. The dashboard calculates department-level predicted and observed readmission rates from stored encounters instead of presenting placeholder trends.

For each prediction, the application transforms the encounter through the fitted Logistic Regression preprocessing pipeline and aggregates signed coefficient contributions by original feature, relative to the training-set mean. These are model-based log-odds contributions, not SHAP values and not causal effects. A patient-group holdout prevents encounters for the same patient from appearing in both the training and test partitions.

## System Design

The system is divided into three deployable layers:

1. **Frontend:** A React single-page application built with Vite, React Router, Axios, Recharts, and custom responsive CSS. It provides login, model metrics, department comparisons, patient directory and CSV upload, prioritized worklist, clinician review, follow-up tracking, and editable discharge-instruction drafts.
2. **API and ML service:** A Python FastAPI application exposes versioned REST endpoints under `/api/v1`. Pydantic validates request bodies; SQLAlchemy maps application records; bcrypt hashes demo-user passwords; signed JWTs authenticate protected workflows. The scikit-learn Logistic Regression pipeline is trained from UCI data, evaluated on a patient-group holdout, persisted with its metrics and reference values, and loaded by the API for scoring and feature attribution.
3. **Persistence and deployment:** SQLite is the local-development default. Docker Compose configures PostgreSQL for containerized deployment, with separate frontend and backend services and persistent database/model volumes. SQLAlchemy creates application tables at startup.

Core records include users, patients, admissions, predictions, interventions, clinician reviews, follow-ups, and discharge summaries. Dataset encounters have observed outcomes; newly imported encounters remain marked as outcome-unknown so they are excluded from observed-rate calculations. The discharge-instructions screen uses three explicitly synthetic scenarios stored in a separate draft table; they do not enter patient records, risk scoring, worklists, or analytics. Draft copy is available in English, Tamil, Malayalam, Hindi, Telugu, and Kannada, includes no medication dosing, and requires clinician approval before sharing. Translation runs from bundled copy without an external service.

## Limitations and Next Steps

The baseline model has a completed grouped holdout evaluation, but its performance is modest and its probabilities are not clinically calibrated. The evaluation is not clinical validation; the demo database uses a limited sample of deduplicated UCI encounters and is not representative of a hospital population. The source dataset does not provide suitable admission dates, medication names, doses, or hospital contact details; real-data workflows continue to show prompts for these missing details. The separate discharge demo uses clearly labeled fictional data and is not for patient care. Bundled language drafts are not certified translations and must be reviewed by a clinician before sharing. Before any real clinical use, the system needs data-governance and privacy review, external validation, subgroup and calibration analysis, secure production secrets and access controls, audit/retention policies, and clinical oversight of thresholds and workflows. Predictions and intervention suggestions remain advisory and require review by authorized healthcare professionals.
