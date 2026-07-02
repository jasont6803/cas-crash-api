# NZ Crash Severity API

A machine learning API that predicts whether a New Zealand road crash will result in serious or fatal injury, trained on the Waka Kotahi Crash Analysis System (CAS) dataset.

**Live endpoint:** `https://cas-crash-api-production.up.railway.app`

---

## What it does

Given road conditions at the time of a crash — speed limit, weather, traffic control, light conditions, and vehicles involved — the API returns a severity prediction and a probability score.

This is a binary classification problem: **serious or fatal** vs **minor or non-injury**, based on the worst injury sustained in the crash.

---

## Quick start

```bash
curl -X POST https://cas-crash-api-production.up.railway.app/predict \
  -H "Content-Type: application/json" \
  -d '{
    "speedLimit": 100,
    "worstWeather": "Heavy rain",
    "trafficControl": "Nil",
    "roadSurface": "Sealed",
    "light": "Dark",
    "truck": 1,
    "motorcycle": 0,
    "pedestrian": 0
  }'
```

```json
{
  "prediction": "minor_or_non_injury",
  "probability": 0.4514,
  "model_version": "1.0.0"
}
```

---

## Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Server and model status |
| `POST` | `/predict` | Crash severity prediction |
| `GET` | `/metrics` | Model performance information |
| `GET` | `/docs` | Interactive Swagger UI |

### POST /predict

**Request body**

| Field | Type | Required | Values |
|---|---|---|---|
| `speedLimit` | int | Yes | 0–110 (km/h) |
| `worstWeather` | string | Yes | `Fine`, `Light rain`, `Mist or Fog`, `Heavy rain`, `Strong wind`, `Hail or Sleet`, `Frost`, `Snow` |
| `trafficControl` | string | Yes | `Nil`, `Unknown`, `Give way`, `Traffic Signals`, `Stop` |
| `roadSurface` | string | Yes | `Sealed`, `Unsealed`, `End of seal`, `Null` |
| `light` | string | Yes | `Bright sun`, `Overcast`, `Twilight`, `Dark`, `Unknown` |
| `truck` | int | No (default 0) | Number of trucks involved |
| `motorcycle` | int | No (default 0) | Number of motorcycles involved |
| `pedestrian` | int | No (default 0) | Number of pedestrians involved |

**Response**

```json
{
  "prediction": "serious_or_fatal",
  "probability": 0.73,
  "model_version": "1.0.0"
}
```

Invalid inputs return a `422 Validation Error` with a descriptive message identifying the field and constraint that failed.

---

## Model card

### Overview

| | |
|---|---|
| **Task** | Binary classification — serious/fatal vs minor/non-injury |
| **Algorithm** | Random Forest (100 estimators) |
| **Training data** | NZTA CAS dataset, 200,000 crash sample |
| **AUC-ROC** | 0.734 (full dataset model) |
| **Model version** | 1.0.0 |

### Dataset

The [Crash Analysis System (CAS)](https://opendata-nzta.opendata.arcgis.com) contains every police-reported road crash in New Zealand since 1 January 2000. This model was trained on a 200,000 row random sample of the full dataset.

**Licence:** Open Government Licence — New Zealand

### Target variable

`crashSeverity` was collapsed from four levels to binary:

- **1 — Serious or Fatal:** at least one person was hospitalised or died
- **0 — Minor or Non-Injury:** no hospitalisation required

This reflects the practical question the API answers: *given these road conditions, is there a real risk of serious harm?*

### Features

| Feature | Type | Description |
|---|---|---|
| `speedLimit` | Numeric | Posted speed limit at crash location (km/h) |
| `worstWeather` | Categorical | Most severe weather condition present — engineered from `weatherA` and `weatherB` |
| `trafficControl` | Categorical | Traffic control type at crash location |
| `roadSurface` | Categorical | Road surface type |
| `light` | Categorical | Light conditions at time of crash |
| `truck` | Numeric | Number of trucks involved |
| `motorcycle` | Numeric | Number of motorcycles involved |
| `pedestrian` | Numeric | Number of pedestrians involved |

### Feature engineering

**worstWeather** was engineered from two raw columns (`weatherA`, `weatherB`) by defining a severity ranking and taking the worse of the two conditions per crash:

```
Fine < Light rain < Mist or Fog < Heavy rain < Strong wind < Hail or Sleet < Frost < Snow
```

**Count columns** (`pedestrian`, `truck`, `motorcycle`) store null when the vehicle type was not involved — not when data was missing. Nulls were filled with 0.

### Class imbalance

The dataset is imbalanced: approximately 7% serious/fatal, 93% minor/non-injury. Addressed with `class_weight='balanced'` in the RandomForestClassifier, which weights the minority class ~13x higher during training. Evaluated with AUC-ROC rather than accuracy.

### Performance

| Metric | Value |
|---|---|
| AUC-ROC | 0.734 |
| Recall (serious/fatal) | 0.66 |
| Precision (serious/fatal) | 0.14 |

The model prioritises recall over precision — catching 66% of genuine serious crashes at the cost of some false positives. For road safety applications, missing a serious crash is worse than a false alarm.

### Known limitations

- **Under-reporting:** minor crashes are systematically under-reported to police relative to serious ones, which may bias the training distribution
- **No time-of-day feature:** the CAS dataset does not include crash time, removing a potentially strong predictor
- **Sampled training data:** the deployed model was trained on 200,000 rows rather than the full 913,000 — a constraint of the deployment environment
- **Geographic scope:** trained exclusively on New Zealand data. Not validated for use in other countries
- **Not for operational use:** this model is a portfolio project and has not been validated for road safety decision-making

---

## Tech stack

| Layer | Technology |
|---|---|
| Model | scikit-learn — Random Forest pipeline |
| API | FastAPI + Pydantic |
| Server | Uvicorn |
| Container | Docker |
| Deployment | Railway |
| Language | Python 3.12 |

---

## Running locally

**Prerequisites:** Python 3.11+, Docker

**With Docker (recommended)**

```bash
git clone https://github.com/jasont6803/cas-crash-api.git
cd cas-crash-api

# add the CAS CSV to data/ (download from opendata-nzta.opendata.arcgis.com)
# then build and run
docker build -t cas-crash-api .
docker run -p 8000:8000 cas-crash-api
```

Visit `http://localhost:8000/docs` for the interactive Swagger UI.

**Without Docker**

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements-prod.txt
python train.py
uvicorn app.main:app --reload
```

---

## Project structure

```
cas-crash-api/
├── app/
│   ├── main.py          # FastAPI endpoints
│   ├── model.py         # model loading and prediction
│   └── schemas.py       # Pydantic request/response schemas
├── data/
│   └── cas_crashes_sample.csv   # 200k row training sample
├── train.py             # training script — runs at Docker build time
├── Dockerfile
├── requirements-prod.txt
└── README.md
```

---

## Data source

Waka Kotahi NZ Transport Agency — Crash Analysis System (CAS)
`opendata-nzta.opendata.arcgis.com` — search "CAS data"
Licenced under the Open Government Licence
