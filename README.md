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

The local backend uses SQLite by default and downloads the UCI Diabetes 130-US Hospitals dataset, trains/saves a logistic regression model, and seeds real dataset encounters. It does not generate synthetic patient records.

## Docker

```bash
docker compose up --build
```

Open `http://localhost:5173`. API documentation is available at `http://localhost:8000/docs`.

## Clinical use

This application is decision support only. It does not diagnose patients, prescribe medication, determine treatment, or independently authorize discharge. All recommendations require appropriate clinical review.
